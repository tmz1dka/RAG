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

# "ARTICLE D14: ARRANGEMENTS FOR NEW ENTRANTS", "APPENDIX D1: DEFINITIONS ..."
#
# The colon and a following title are both required. Accepting a bare full
# stop instead matched cross-references inside prose - "Article D1.1.1." on
# page 45 of Section D - which ended appendix mode early and silently dropped
# every definition after it.
HEADING_RE = re.compile(
    r"^(ARTICLE|APPENDIX)\s+([A-F]\d{1,2}):\s*(\S.+)$", re.IGNORECASE
)

# A defined term opening a definitions entry: "Adjustments" means ...
DEFINITION_RE = re.compile(r'^["“”]([^"“”]{2,90})["“”]\s*means')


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


def render_table(table) -> str:
    """Render a table so empty cells keep their column position.

    Plain text extraction drops blank cells, so the points table's "6th" row
    reads "6th 4 6 8" - four columns collapsed to three values, with no way to
    tell which column the 4 belongs to. A model reading that will state a
    confident, wrong number. Rendering row by row with an explicit marker for
    blanks keeps the alignment recoverable.
    """

    try:
        rows = table.extract()
    except Exception:  # noqa: BLE001 - a malformed table should not stop the parse
        return ""

    grid = [
        [normalise(str(c)) if c is not None else "" for c in row]
        for row in rows
    ]
    grid = [row for row in grid if any(row)]
    if not grid:
        return ""

    # Merged and spanning cells leave columns that are empty top to bottom.
    # Keeping them buries the real values in padding; dropping them keeps the
    # surviving columns aligned, which is the whole point of this rendering.
    width = max(len(row) for row in grid)
    grid = [row + [""] * (width - len(row)) for row in grid]
    keep = [i for i in range(width) if any(row[i] for row in grid)]
    if not keep:
        return ""
    grid = [[row[i] for i in keep] for row in grid]

    # A header cell spanning two columns leaves its label in one column and the
    # values beneath it in the other, so headings and figures end up alternating
    # and no longer line up. Where two neighbouring columns never both carry a
    # value in the same row, they are one logical column split by a merged cell.
    merged = True
    while merged and len(grid[0]) > 1:
        merged = False
        for i in range(len(grid[0]) - 1):
            if all(not (row[i] and row[i + 1]) for row in grid):
                grid = [
                    row[:i] + [row[i] or row[i + 1]] + row[i + 2 :] for row in grid
                ]
                merged = True
                break

    rendered = [
        " | ".join(cell if cell else "(blank)" for cell in row) for row in grid
    ]
    return "TABLE: " + " ;; ".join(rendered)


def iter_lines(doc: pymupdf.Document) -> Iterator[Line]:
    """Yield visible body lines, dropping page furniture and invisible text.

    Lines falling inside a detected table are replaced by one structured
    rendering of that table, so tabular values are not emitted twice.
    """

    for pno in range(doc.page_count):
        page = doc[pno]

        lines: list[Line] = []
        for block in page.get_text("dict")["blocks"]:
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
                lines.append(
                    Line(
                        page=pno + 1,
                        x0=min(s["bbox"][0] for s in spans),
                        y0=y0,
                        text=normalise("".join(s["text"] for s in spans)),
                        colors={s["color"] for s in spans},
                        bold=any("bold" in s["font"].lower() for s in spans),
                    )
                )

        # A contents entry is a left-hand label with the page it points at
        # right-aligned on the same row. Both halves are dropped: left in, the
        # label looks exactly like a real heading and opens a section in the
        # middle of the table of contents, which then swallows the preamble.
        page_refs = [
            line.y0
            for line in lines
            if line.x0 > 450 and re.fullmatch(r"\d{1,3}", line.text)
        ]
        if page_refs:
            lines = [
                line
                for line in lines
                if not any(abs(line.y0 - y) < 3.0 for y in page_refs)
            ]

        try:
            found = page.find_tables().tables
        except Exception:  # noqa: BLE001 - table finding is best-effort
            found = []

        # Replace a table's lines with the structured rendering only when that
        # rendering actually keeps the words and figures it is replacing.
        # Table detection is approximate, and an over-eager match would
        # silently delete prose - the worst failure mode available here.
        replaced: dict[int, str] = {}
        for table in found:
            text = render_table(table)
            if not text:
                continue
            bbox = table.bbox
            covered = [
                i
                for i, line in enumerate(lines)
                if bbox[0] - 2 <= line.x0 <= bbox[2] + 2
                and bbox[1] - 2 <= line.y0 <= bbox[3] + 2
            ]
            if not covered:
                continue
            raw_tokens = set(
                re.findall(r"[A-Za-z0-9][\w,.%-]*", " ".join(lines[i].text for i in covered))
            )
            kept = set(re.findall(r"[A-Za-z0-9][\w,.%-]*", text))
            if raw_tokens and len(raw_tokens & kept) / len(raw_tokens) < 0.9:
                continue  # rendering would lose content; keep the raw lines
            replaced[covered[0]] = text
            for i in covered[1:]:
                replaced.setdefault(i, "")

        for i, line in enumerate(lines):
            if i in replaced:
                if replaced[i]:
                    yield Line(
                        page=line.page,
                        x0=BODY_MIN_X,  # attach to the article in force
                        y0=line.y0,
                        text=replaced[i],
                        colors={0},
                        bold=False,
                    )
                continue
            yield line


def parse_articles(doc: pymupdf.Document) -> tuple[list[Article], dict]:
    """Group lines into articles, skipping the table of contents."""

    articles: list[Article] = []
    current: Optional[Article] = None
    pending_number: Optional[tuple[str, Line]] = None
    appendix: Optional[str] = None
    body_started = False
    stats = Counter()

    for line in iter_lines(doc):
        match = ARTICLE_RE.match(line.text) if line.is_gutter else None

        # A heading in the gutter ends the preceding article. Without this,
        # an appendix set full-width at the gutter x - Section D's definitions
        # start on page 41 - has its indented sub-clauses swallowed by the last
        # numbered article, pages earlier, which then cites the wrong rule.
        if not match and line.is_gutter:
            heading = HEADING_RE.match(line.text)
            # Every heading also appears in the table of contents, where it
            # looks identical. Rather than trying to tell the two apart by
            # shape, no section is opened until the body has demonstrably
            # started - the first numbered article carrying real prose.
            if heading and not body_started:
                heading = None
            if heading:
                pending_number = None
                kind, code = heading.group(1).upper(), heading.group(2)
                appendix = f"App.{code}" if kind == "APPENDIX" else None
                stats["section_breaks"] += 1

                # Open a section-level article rather than dropping to None.
                # Text sitting under a heading before the first numbered
                # anchor is real regulatory content; discarding it loses the
                # preamble of every section.
                current = Article(
                    article=appendix or code,
                    title=heading.group(3).strip(),
                    page_start=line.page,
                )
                articles.append(current)
                continue

        # Inside a definitions appendix each defined term is its own citable
        # unit, so the terms stay retrievable instead of being dropped.
        if appendix and not match and line.is_gutter:
            term = DEFINITION_RE.match(line.text)
            if term:
                current = Article(
                    article=appendix,
                    title=term.group(1).strip(),
                    page_start=line.page,
                )
                articles.append(current)
                stats["definitions"] += 1
                current.lines.append(line)
                continue
            if current is not None and current.article == appendix:
                current.lines.append(line)
                continue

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
                if len(line.text) > 120:
                    body_started = True
            continue

        if current is not None and line.is_body:
            current.lines.append(line)
            if not body_started and len(line.text) > 120:
                body_started = True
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
