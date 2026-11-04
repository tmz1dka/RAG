#!/usr/bin/env python3
"""Rank drafted gold questions by how much they leak their source wording.

A question drafted from an article tends to reuse that article's distinctive
vocabulary. Retrieval then matches on the shared words rather than on meaning,
and Hit@5 measures the leak instead of the system. This ranks the drafted
questions worst-first so the review effort goes where it changes the numbers.

Two signals, which agree often enough to be worth combining:

* overlap - the share of a question's content words that appear in its own
  gold article. High overlap means the question is partly a quotation.
* keyword rank - where plain BM25 (no vectors) placed the gold article. Rank 1
  from keyword alone, on a question about dense legal prose, usually means the
  question handed the search engine its own answer.

Rewrite the top of this list in your own words - same facts, same answer, a
fan's phrasing rather than the regulation's.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
GOLD_PATH = EVAL_DIR / "gold_set.jsonl"
CACHE_PATH = EVAL_DIR / "results" / "cache.jsonl"
CHUNKS_PATH = EVAL_DIR.parent / "data" / "chunks.jsonl"

STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had",
    "her", "was", "one", "our", "out", "has", "him", "his", "how", "its", "may",
    "new", "now", "old", "see", "two", "who", "did", "get", "use", "what", "when",
    "with", "that", "this", "from", "they", "been", "have", "were", "will",
    "would", "there", "their", "which", "about", "under", "must", "shall",
    "does", "into", "such", "than", "then", "them", "these", "those", "during",
    "being", "each", "other", "more", "most", "some", "only", "also", "upon",
    "formula", "regulations", "article", "f1",
}


def content_words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z]+", text.lower())
        if len(word) > 3 and word not in STOPWORDS
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=25, help="How many to list.")
    parser.add_argument("--all", action="store_true", help="List every drafted question.")
    args = parser.parse_args()

    gold = [json.loads(l) for l in GOLD_PATH.open(encoding="utf-8") if l.strip()]

    by_article: dict[str, str] = {}
    if CHUNKS_PATH.exists():
        for line in CHUNKS_PATH.open(encoding="utf-8"):
            chunk = json.loads(line)
            by_article.setdefault(chunk["article"], chunk["content"])
    else:
        print("data/chunks.jsonl missing; run scripts/parse_regs.py", file=sys.stderr)
        return 1

    keyword_rank: dict[str, int] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.open(encoding="utf-8"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not row["k"].startswith("t1:keyword:"):
                continue
            qid = row["k"].rsplit(":", 1)[-1].split(".")[0]
            entry = next((g for g in gold if g["id"] == qid), None)
            if not entry:
                continue
            retrieved = row["v"].get("retrieved", [])
            golds = set(entry["gold_articles"])
            keyword_rank[qid] = next(
                (i for i, a in enumerate(retrieved, 1) if a in golds), 0
            )

    rows = []
    for entry in gold:
        if not entry["answerable"] or "DRAFT" not in (entry.get("notes") or ""):
            continue
        article = entry["gold_articles"][0]
        source = by_article.get(article, "")
        qwords = content_words(entry["question"])
        if not qwords:
            continue
        overlap = len(qwords & content_words(source)) / len(qwords)
        rank = keyword_rank.get(entry["id"], 0)
        # Rank 1 is the strongest single indicator; overlap breaks ties.
        rows.append((overlap + (0.35 if rank == 1 else 0.0), overlap, rank, entry))

    rows.sort(key=lambda r: -r[0])
    shown = rows if args.all else rows[: args.top]

    print(f"{len(rows)} drafted questions. Worst-first by wording leak:\n")
    print(f"{'ID':<6} {'OVERLAP':>8} {'KW RANK':>8}  QUESTION")
    for _, overlap, rank, entry in shown:
        flag = "rank1" if rank == 1 else (f"#{rank}" if rank else "miss")
        print(f"{entry['id']:<6} {overlap:>7.0%} {flag:>8}  {entry['question'][:74]}")

    high = sum(1 for _, o, _, _ in rows if o >= 0.5)
    print(f"\n{high} question(s) reuse at least half their article's vocabulary.")
    print("Rewrite those first; they are the ones inflating Hit@5.")
    print(f"\nEdit them in {GOLD_PATH}, then run eval/validate_gold_set.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
