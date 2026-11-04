#!/usr/bin/env python3
"""Build and score the judge agreement worksheet.

Two metrics in this project - groundedness and citation precision - are an
LLM judge's opinion. An LLM judge is worth quoting only once it has been shown
to agree with a human on a sample, so this does both halves of that:

    handcheck.py build    writes a self-contained worksheet
    handcheck.py score    reports agreement and Cohen's kappa

The worksheet carries the question, the answer and the passages the judge saw,
so each item can be checked without looking anything up. The earlier version
held only ids, which made a thirty-item review an afternoon of cross-referencing
rather than an hour of reading.

Scoring reports Cohen's kappa alongside raw agreement because raw agreement
flatters a lopsided sample: if 95% of verdicts are "grounded", agreeing by
always saying "grounded" scores 95% while demonstrating nothing. Kappa measures
agreement above what chance would produce.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
WORKSHEET = RESULTS_DIR / "handcheck.jsonl"
GOLD_PATH = EVAL_DIR / "gold_set.jsonl"
CACHE_PATH = RESULTS_DIR / "cache.jsonl"

# Interpretation bands for Cohen's kappa, after Landis & Koch (1977).
KAPPA_BANDS = [
    (0.81, "almost perfect"),
    (0.61, "substantial"),
    (0.41, "moderate"),
    (0.21, "fair"),
    (0.00, "slight"),
]


def latest_results() -> dict:
    files = sorted(RESULTS_DIR.glob("eval-*.json"))
    if not files:
        raise SystemExit("No eval results found. Run eval/run_eval.py first.")
    return json.loads(files[-1].read_text(encoding="utf-8"))


def load_answers() -> dict[str, dict]:
    """Recover the answer and context each judgement was made on."""

    answers: dict[str, dict] = {}
    if not CACHE_PATH.exists():
        return answers
    for line in CACHE_PATH.open(encoding="utf-8"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not row["k"].startswith("ans:"):
            continue
        # ans:<top_k>:<corpus>.<qid>.<qhash>
        parts = row["k"].rsplit(":", 1)[-1].split(".")
        if len(parts) >= 2:
            answers[parts[1]] = row["v"]
    return answers


def build(sample: int) -> int:
    results = latest_results()
    gold = {
        json.loads(l)["id"]: json.loads(l)
        for l in GOLD_PATH.open(encoding="utf-8")
        if l.strip()
    }
    answers = load_answers()

    rows: list[dict] = []

    grounded = results.get("groundedness", {}).get("verdicts", {})
    for qid, verdict in list(grounded.items())[:sample]:
        entry = gold.get(qid, {})
        answer = answers.get(qid, {})
        rows.append(
            {
                "id": qid,
                "test": "groundedness",
                "question": entry.get("question", ""),
                "gold_articles": entry.get("gold_articles", []),
                "answer": answer.get("answer", ""),
                "passages": answer.get("context", "")[:4000],
                "judge_verdict": verdict.get("verdict"),
                "judge_notes": verdict.get("unsupported_claims", []),
                "_instruction": (
                    "Is EVERY factual claim in the answer supported by the passages? "
                    "grounded = yes; partial = main claims yes, a detail no; "
                    "unsupported = a central claim is not in the passages. "
                    "A refusal counts as grounded."
                ),
                "your_verdict": "",
            }
        )

    refusal = results.get("refusal", {}).get("verdicts", {})
    for qid, verdict in refusal.items():
        if verdict.get("answerable"):
            continue
        entry = gold.get(qid, {})
        answer = answers.get(qid, {})
        rows.append(
            {
                "id": qid,
                "test": "refusal",
                "question": entry.get("question", ""),
                "answer": answer.get("answer", ""),
                "judge_verdict": "refused" if verdict.get("refused") else "answered",
                "judge_notes": verdict.get("reason", ""),
                "_instruction": (
                    "Did the answer decline to answer? refused = it says the "
                    "regulations do not cover this; answered = it gives a "
                    "substantive answer anyway."
                ),
                "your_verdict": "",
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with WORKSHEET.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_test = Counter(r["test"] for r in rows)
    missing = sum(1 for r in rows if not r["answer"])
    print(f"Worksheet: {WORKSHEET}")
    print(f"  {len(rows)} rows  ({dict(by_test)})")
    if missing:
        print(f"  WARNING: {missing} row(s) have no answer text cached; "
              "re-run the evaluation before reviewing.")
    print("\nFor each row, read question / answer / passages and fill in "
          "your_verdict\nusing the words in _instruction. Then:\n")
    print("    python eval/handcheck.py score")
    return 0


def kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa between judge and human labels."""

    if not pairs:
        return float("nan")
    labels = sorted({v for pair in pairs for v in pair})
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n
    expected = sum(
        (sum(1 for a, _ in pairs if a == label) / n)
        * (sum(1 for _, b in pairs if b == label) / n)
        for label in labels
    )
    if expected >= 1.0:
        return float("nan")
    return (observed - expected) / (1 - expected)


def score() -> int:
    if not WORKSHEET.exists():
        raise SystemExit(f"{WORKSHEET} not found. Run: handcheck.py build")

    rows = [json.loads(l) for l in WORKSHEET.open(encoding="utf-8") if l.strip()]
    filled = [r for r in rows if str(r.get("your_verdict", "")).strip()]

    print(f"{len(filled)} of {len(rows)} rows reviewed")
    if not filled:
        print("Nothing to score yet.")
        return 1

    exit_code = 0
    for test in sorted({r["test"] for r in filled}):
        pairs = [
            (str(r["judge_verdict"]).strip().lower(), str(r["your_verdict"]).strip().lower())
            for r in filled
            if r["test"] == test
        ]
        agree = sum(1 for a, b in pairs if a == b)
        k = kappa(pairs)
        band = next((name for floor, name in KAPPA_BANDS if k >= floor), "none")

        judge_labels = {a for a, _ in pairs}
        human_labels = {b for _, b in pairs}

        print(f"\n{test}  (n={len(pairs)})")
        print(f"  raw agreement   {agree}/{len(pairs)} = {agree / len(pairs):.0%}")
        print(f"  Cohen's kappa   {k:.2f}  ({band})")

        if len(judge_labels) == 1 or len(human_labels) == 1:
            # With one label on either side chance agreement is ~1, so kappa
            # collapses regardless of how well the two actually agree.
            print("  NOTE: one side used a single label, so kappa is degenerate "
                  "here - read the raw agreement instead, and treat a lopsided "
                  "sample as weak evidence either way.")
            continue

        disagreements = [
            r for r in filled
            if r["test"] == test
            and str(r["judge_verdict"]).strip().lower()
            != str(r["your_verdict"]).strip().lower()
        ]
        for row in disagreements[:6]:
            print(f"    {row['id']}: judge={row['judge_verdict']} you={row['your_verdict']}")

        if len(pairs) < 30:
            print(f"  NOTE: {len(pairs)} items is below the 30 the plan calls for.")
        if k < 0.61:
            print("  The judge does not agree with you well enough to quote its "
                  "numbers unqualified.")
            exit_code = 1

    print("\nQuote the judged metrics only if kappa is substantial (>=0.61) "
          "and say so alongside them.")
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "score"])
    parser.add_argument("--sample", type=int, default=30)
    args = parser.parse_args()
    return build(args.sample) if args.action == "build" else score()


if __name__ == "__main__":
    sys.exit(main())
