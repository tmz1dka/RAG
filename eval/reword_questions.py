#!/usr/bin/env python3
"""Reword gold questions that reuse their source article's wording.

A question drafted from an article tends to borrow that article's distinctive
vocabulary. Retrieval then matches on shared words rather than on meaning, and
Hit@5 measures the leak instead of the system. This rewrites the worst
offenders in ordinary language while keeping the same answer and the same gold
article.

Two guards, because a rewrite can fail in two different ways:

* It can fail to reduce the leak. Overlap is recomputed afterwards and a
  rewrite that does not improve it is discarded.
* It can change what is being asked, so the labelled article no longer answers
  it. A second model pass checks the rewritten question against the article
  text and rejects it if the article no longer answers it.

What this deliberately does NOT do is check whether the reworded question still
retrieves well. Keeping only questions the system can answer is exactly the
circularity the gold set was built to avoid - it would select for the system
under test and inflate every retrieval number.

Rewrites are still machine-written. This reduces the leak; it does not make the
set equivalent to one written by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(EVAL_DIR.parent / "scripts"))

from _common import load_env, openai_client, require  # noqa: E402
from review_queue import content_words  # noqa: E402

GOLD_PATH = EVAL_DIR / "gold_set.jsonl"
CHUNKS_PATH = EVAL_DIR.parent / "data" / "chunks.jsonl"

REWRITE_SYSTEM = """You rewrite evaluation questions so they ask the same thing \
in ordinary language.

You are given a regulation article and a question drafted from it. The question \
borrows too much of the article's own wording, which lets a keyword search find \
the answer without understanding anything.

Rewrite it so that:
- It asks for exactly the same fact, with the same correct answer.
- It uses the words a knowledgeable fan would use, NOT the regulation's \
terminology. Say "flex" for deflection, "crash test" for static load test, \
"weigh" for mass, "fined" for financial penalty, and so on.
- It reuses as few distinctive words from the article as possible. Common words \
are fine; technical nouns lifted from the text are not.
- It stays specific enough to have one definite answer.
- It never mentions an article number.

Reply with JSON only: {"question": "..."}"""

VERIFY_SYSTEM = """You check whether a regulation article answers a question.

Answer true only if the article's text genuinely contains the answer - not \
merely that it is on a related topic. If answering would require information \
the article does not state, answer false.

Reply with JSON only: {"answers": true, "why": "one short sentence"}"""


def overlap(question: str, source: str) -> float:
    words = content_words(question)
    if not words:
        return 0.0
    return len(words & content_words(source)) / len(words)


def ask_json(client, deployment: str, system: str, user: str) -> dict | None:
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.4,
            max_tokens=400,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content or "{}")
    except Exception as exc:  # noqa: BLE001 - one failure must not end the run
        print(f"    skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Reword questions above this overlap."
    )
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument(
        "--dry-run", action="store_true", help="Show what would change; write nothing."
    )
    args = parser.parse_args()

    load_env()
    deployment = require("AZURE_OPENAI_CHAT_DEPLOYMENT")
    client = openai_client()

    sources: dict[str, str] = {}
    for line in CHUNKS_PATH.open(encoding="utf-8"):
        chunk = json.loads(line)
        sources.setdefault(chunk["article"], chunk["content"])

    gold = [json.loads(l) for l in GOLD_PATH.open(encoding="utf-8") if l.strip()]

    targets = []
    for entry in gold:
        if not entry["answerable"] or not entry["gold_articles"]:
            continue
        source = sources.get(entry["gold_articles"][0], "")
        if not source:
            continue
        before = overlap(entry["question"], source)
        if before >= args.threshold:
            targets.append((entry, source, before))

    targets.sort(key=lambda t: -t[2])
    print(f"{len(targets)} question(s) at or above {args.threshold:.0%} overlap\n")

    rewritten = rejected_overlap = rejected_meaning = 0
    deltas: list[float] = []

    for entry, source, before in targets:
        best = None
        for _ in range(args.attempts):
            result = ask_json(
                client,
                deployment,
                REWRITE_SYSTEM,
                f"ARTICLE {entry['gold_articles'][0]}:\n{source}\n\n"
                f"QUESTION: {entry['question']}",
            )
            if not result or not result.get("question"):
                continue
            candidate = result["question"].strip()
            after = overlap(candidate, source)
            if after >= before:
                continue  # no improvement; try again
            if best is None or after < best[1]:
                best = (candidate, after)

        if best is None:
            rejected_overlap += 1
            print(f"  {entry['id']}  {before:.0%} -> no improvement, kept original")
            continue

        candidate, after = best
        check = ask_json(
            client,
            deployment,
            VERIFY_SYSTEM,
            f"ARTICLE {entry['gold_articles'][0]}:\n{source}\n\nQUESTION: {candidate}",
        )
        if not check or not check.get("answers"):
            rejected_meaning += 1
            why = (check or {}).get("why", "no verdict")
            print(f"  {entry['id']}  rejected - article no longer answers it ({why})")
            continue

        entry["question"] = candidate
        entry["notes"] = (entry.get("notes") or "") + f" REWORDED (overlap {before:.0%}->{after:.0%})."
        rewritten += 1
        deltas.append(before - after)
        print(f"  {entry['id']}  {before:.0%} -> {after:.0%}  {candidate[:66]}")

    print(f"\nreworded {rewritten}, kept {rejected_overlap} (no improvement), "
          f"rejected {rejected_meaning} (meaning changed)")
    if deltas:
        print(f"mean overlap reduction: {sum(deltas) / len(deltas):.0%}")

    if args.dry_run:
        print("\n--dry-run: gold_set.jsonl unchanged.")
        return 0

    with GOLD_PATH.open("w", encoding="utf-8") as handle:
        for entry in gold:
            entry.pop("_line", None)
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"\nWrote {GOLD_PATH}. Run eval/validate_gold_set.py, then re-run the evaluation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
