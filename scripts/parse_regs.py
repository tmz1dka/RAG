#!/usr/bin/env python3
"""Parse FIA Formula 1 Regulation PDFs into article-aware, citable chunks.

Why not fixed-size chunking: split "B1.8.6" at an arbitrary character count and
you return half a rule with no way to say which rule it was. Retrieval over
regulations is only useful if every chunk carries its article number, so this
parser keys on document structure instead of character offsets.

The FIA PDFs make that practical because their layout is strictly regular:

* Article numbers sit in a left gutter at x ~= 42, bold, in navy (#002d5f).
* Body text starts at x ~= 92, with nested list levels at ~113 and ~135.
* Page furniture (running header, footer, copyright, issue date) lives outside
  the y-band 40..780, and page corner markers are painted in white (#ffffff),
  i.e. invisible. Both would otherwise pollute every single chunk.

Colour is also semantic, which matters for correctness. The FIA's own legend
on page 1 of each document states:

* Black (#000000)   - text unchanged from the previous issue (binding)
* Pink (#ff00ff)    - changed in THIS issue, approved by the WMSC (binding)
* Red (#b02418/#c00000) - governance and advisory-committee information
* Orange (#ff9900)  - references to other FIA documents
* Green (#00b050)   - "non-binding and non-regulatory" commentary

So green text must never be presented as a rule, and pink text is current,
binding regulation that happens to be new - worth flagging rather than hiding,
because "what changed in Issue 09" is answerable from a single document.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import pymupdf
import tiktoken

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

# Layout constants, measured from the 2026 documents (A4, 595x842pt).
GUTTER_MAX_X = 70.0          # article numbers live left of this
BODY_MIN_X = 85.0            # body text starts right of this
HEADER_Y = 40.0              # anything above is the running header
FOOTER_Y = 780.0             # anything below is the footer block

COLOR_INVISIBLE = 0xFFFFFF
COLOR_CHANGED = {0xFF00FF, 0xFF40FF}            # pink: changed this issue
COLOR_NONBINDING = {0x00B050}                   # green: explicitly non-binding
COLOR_STRUCTURE = {0x002D5F, 0x002060, 0x002D5A}  # navy: headings and furniture

# e.g. B1, B1.8, B1.8.6, C13.6.3 - always prefixed by the section letter.
ARTICLE_RE = re.compile(r"^([A-F]\d{1,2}(?:\.\d{1,3})*)\.?$")


@dataclass
class Line:
    """One visual line of text, with the style information we need."""

    page: int
    x0: float
    y0: float
    text: str
    colors: set[int]
    bold: bool

    @property
    def is_gutter(self) -> bool:
        return self.x0 < GUTTER_MAX_X

    @property
    def is_body(self) -> bool:
        return self.x0 >= BODY_MIN_X

    @property
    def changed(self) -> bool:
        return bool(self.colors & COLOR_CHANGED)

    @property
    def nonbinding(self) -> bool:
        return bool(self.colors & COLOR_NONBINDING)


@dataclass
class Article:
    """A single numbered article with its accumulated body text."""

    article: str
    title: Optional[str]
    page_start: int
    lines: list[Line] = field(default_factory=list)

    @property
    def page_end(self) -> int:
        return self.lines[-1].page if self.lines else self.page_start

    def text(self, include_nonbinding: bool) -> str:
        parts = [
            line.text
            for line in self.lines
            if include_nonbinding or not line.nonbinding
        ]
        return normalise(" ".join(parts))

    @property
    def changed_in_issue(self) -> bool:
        return any(line.changed for line in self.lines)

    @property
    def has_nonbinding(self) -> bool:
        return any(line.nonbinding for line in self.lines)


def normalise(text: str) -> str:
    """Collapse the whitespace that PDF extraction scatters through text."""

    text = text.replace(" ", " ").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def iter_lines(doc: pymupdf.Document) -> Iterator[Line]:
    """Yield visible body lines, dropping page furniture and invisible text."""

    for pno in range(doc.page_count):
        for block in doc[pno].get_text("dict")["blocks"]:
            for raw in block.get("lines", []):
                spans = [
                    s
                    for s in raw.get("spans", [])
                    if s["text"].strip() and s["color"] != COLOR_INVISIBLE
                ]
                if not spans:
                    continue

                y0 = min(s["bbox"][1] for s in spans)
                if y0 < HEADER_Y or y0 > FOOTER_Y:
                    continue

                yield Line(
                    page=pno + 1,
                    x0=min(s["bbox"][0] for s in spans),
                    y0=y0,
                    text=normalise("".join(s["text"] for s in spans)),
                    colors={s["color"] for s in spans},
                    bold=any("bold" in s["font"].lower() for s in spans),
                )


def parse_articles(doc: pymupdf.Document) -> tuple[list[Article], dict]:
    """Group lines into articles, skipping the table of contents."""

    articles: list[Article] = []
    current: Optional[Article] = None
    pending_number: Optional[tuple[str, Line]] = None
    stats = Counter()

    for line in iter_lines(doc):
        match = ARTICLE_RE.match(line.text) if line.is_gutter else None

        if match:
            # A bare article number in the gutter opens a new article. Its
            # title, if any, arrives as the next body line on the same row.
            pending_number = (match.group(1), line)
            stats["anchors"] += 1
            continue

        if pending_number is not None:
            number, anchor = pending_number
            pending_number = None

            # A heading renders as number + bold navy title on the same y.
            same_row = abs(line.y0 - anchor.y0) < 6.0
            is_heading = same_row and line.bold and bool(line.colors & COLOR_STRUCTURE)

            current = Article(
                article=number,
                title=line.text if is_heading else None,
                page_start=anchor.page,
            )
            articles.append(current)
            stats["articles"] += 1

            if not is_heading and line.is_body:
                current.lines.append(line)
            continue

        if current is not None and line.is_body:
            current.lines.append(line)
        else:
            stats["orphan_lines"] += 1

    # The contents pages produce anchors with no prose. Drop any leading run of
    # articles whose body is trivially short, which is exactly the TOC.
    first_real = 0
    for idx, art in enumerate(articles):
        if len(art.text(include_nonbinding=True)) > 120:
            first_real = idx
            break
    dropped = articles[:first_real]
    stats["toc_entries_dropped"] = len(dropped)

    return articles[first_real:], dict(stats)


def chunk_article(
    art: Article,
    encoder: tiktoken.Encoding,
    max_tokens: int,
    overlap: float,
    include_nonbinding: bool,
) -> list[dict]:
    """Split one article into token-bounded pieces that all keep its metadata."""

    body = art.text(include_nonbinding=include_nonbinding)
    if not body:
        return []

    if art.title:
        body = f"{art.title}. {body}"

    tokens = encoder.encode(body)
    if len(tokens) <= max_tokens:
        windows = [tokens]
    else:
        step = max(1, int(max_tokens * (1.0 - overlap)))
        windows = [tokens[i : i + max_tokens] for i in range(0, len(tokens), step)]
        # A trailing sliver adds noise without adding meaning.
        if len(windows) > 1 and len(windows[-1]) < max_tokens * 0.2:
            windows.pop()

    return [
        {
            "article": art.article,
            "article_title": art.title,
            "part": part,
            "page_start": art.page_start,
            "page_end": art.page_end,
            "content": encoder.decode(window),
            "token_count": len(window),
            "changed_in_issue": art.changed_in_issue,
            "has_nonbinding": art.has_nonbinding,
        }
        for part, window in enumerate(windows)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument(
        "--overlap", type=float, default=0.15, help="Fraction of overlap, 0.0-0.5."
    )
    parser.add_argument(
        "--include-nonbinding",
        action="store_true",
        help="Keep green 'non-binding and non-regulatory' commentary in chunk text.",
    )
    parser.add_argument(
        "--summary", action="store_true", help="Print per-document stats and exit."
    )
    parser.add_argument(
        "--show", type=str, default=None, help="Print chunks for one article, e.g. B1.8.6"
    )
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        print("No manifest. Run scripts/download_regs.py first.", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    encoder = tiktoken.get_encoding("cl100k_base")
    all_chunks: list[dict] = []

    quiet = bool(args.show)
    if not quiet:
        print(
            f"{'DOCUMENT':<34} {'PAGES':>6} {'ARTS':>6} {'CHUNKS':>7} "
            f"{'TOC':>5} {'CHANGED':>8} {'MED TOK':>8}"
        )
    for entry in manifest["documents"]:
        path = DATA_DIR / entry["local_name"]
        doc = pymupdf.open(path)
        articles, stats = parse_articles(doc)

        doc_chunks: list[dict] = []
        # A handful of articles repeat their own number on the same page with a
        # different heading - B1.5.11 is both "Rain Hazard" and "Normal & Low
        # Grip Condition(s)" on page 8. Count occurrences so each keeps its own
        # id instead of overwriting its namesake.
        occurrences: Counter[tuple[str, int]] = Counter()

        for art in articles:
            occurrences[(art.article, art.page_start)] += 1
            occurrence = occurrences[(art.article, art.page_start)]

            for chunk in chunk_article(
                art, encoder, args.chunk_tokens, args.overlap, args.include_nonbinding
            ):
                chunk.update(
                    {
                        # Page is part of the key because Section B's appendices
                        # restate article numbers with different text for
                        # alternative session formats - B2.5.2 appears on p24,
                        # p95 and p100. Keying on article alone silently
                        # overwrites those variants.
                        "id": (
                            f"{entry['doc_type']}"
                            f"-{chunk['article'].lower().replace('.', '-')}"
                            f"-p{chunk['page_start']}"
                            f"-{chunk['part']}"
                            + (f"-o{occurrence}" if occurrence > 1 else "")
                        ),
                        "document": entry["display_name"],
                        "section": entry["section"],
                        "doc_type": entry["doc_type"],
                        "season": entry["season"],
                        "issue": entry["issue"],
                        "revision_date": entry["revision_date"],
                    }
                )
                doc_chunks.append(chunk)

        toks = sorted(c["token_count"] for c in doc_chunks)
        median = toks[len(toks) // 2] if toks else 0
        changed = sum(1 for c in doc_chunks if c["changed_in_issue"])
        if not quiet:
            print(
                f"{entry['local_name']:<34} {doc.page_count:>6} {len(articles):>6} "
                f"{len(doc_chunks):>7} {stats.get('toc_entries_dropped', 0):>5} "
                f"{changed:>8} {median:>8}"
            )
        all_chunks.extend(doc_chunks)

    # A collision here means chunks would be silently overwritten at index
    # time, so fail loudly rather than quietly losing regulation text.
    seen = Counter(c["id"] for c in all_chunks)
    collisions = {cid: n for cid, n in seen.items() if n > 1}
    if collisions:
        print(
            f"\nERROR: {len(collisions)} duplicate chunk id(s), "
            f"{sum(n - 1 for n in collisions.values())} chunks would be lost:",
            file=sys.stderr,
        )
        for cid, n in list(collisions.items())[:5]:
            print(f"  {cid} x{n}", file=sys.stderr)
        return 1

    if not quiet:
        missing = [c["id"] for c in all_chunks if not c["article"]]
        print(f"\nTOTAL: {len(all_chunks)} chunks, {len(missing)} without an article number")
        print(f"Changed in current issue: {sum(1 for c in all_chunks if c['changed_in_issue'])}")
        print(f"Containing non-binding text: {sum(1 for c in all_chunks if c['has_nonbinding'])}")

    if args.show:
        matches = [c for c in all_chunks if c["article"] == args.show]
        if not matches:
            print(f"No article {args.show!r} found.")
        for chunk in matches:
            flags = []
            if chunk["changed_in_issue"]:
                flags.append("CHANGED-THIS-ISSUE")
            if chunk["has_nonbinding"]:
                flags.append("CONTAINS-NON-BINDING")
            print(
                f"\n--- {chunk['document']}\n"
                f"    Article {chunk['article']}"
                f"{' — ' + chunk['article_title'] if chunk['article_title'] else ''}\n"
                f"    p{chunk['page_start']}"
                f"{'-' + str(chunk['page_end']) if chunk['page_end'] != chunk['page_start'] else ''}"
                f", part {chunk['part']}, {chunk['token_count']} tokens"
                f"{'  [' + ', '.join(flags) + ']' if flags else ''}"
            )
            print(f"\n{chunk['content']}")

    if not args.summary and not args.show:
        with CHUNKS_PATH.open("w", encoding="utf-8") as handle:
            for chunk in all_chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        print(f"\nWrote {CHUNKS_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
