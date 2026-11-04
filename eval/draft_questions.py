#!/usr/bin/env python3
"""Draft candidate evaluation questions from the regulation text.

These are CANDIDATES, not gold. They are written to eval/candidates.jsonl for
review; promoting them into eval/gold_set.jsonl is a human decision.

Method, and why it is this way:

* Questions are generated from an article's own text, never by querying the
  retrieval system. Generating from retrieval would be circular - it would
  select for questions the system already answers and inflate Hit@5.
* Because each question is written from one article, its gold label is correct
  by construction rather than guessed.
* Articles are sampled stratified across the six documents so the set is not
  dominated by Section C, which has roughly half the corpus.

Known bias, which the review pass exists to correct: a model writing a question
from a passage tends to reuse that passage's distinctive wording, which
flatters keyword retrieval. The prompt forbids lifting phrasing, but rewording
candidates in your own voice is the real mitigation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _common import DATA_DIR, load_env, openai_client, require  # noqa: E402

CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
OUT_PATH = Path(__file__).resolve().parent / "candidates.jsonl"

MIN_TOKENS = 90  # below this an article is usually a heading or a stub

QUESTION_SYSTEM = """You write evaluation questions for a retrieval system over \
the FIA Formula 1 Regulations.

Given one article, write ONE question that a knowledgeable Formula 1 follower \
might genuinely ask, and that is answerable from this article alone.

Hard requirements:
- Do NOT mention or allude to the article number.
- Do NOT reuse the article's distinctive phrasing. Ask in natural, everyday \
wording a fan would use, not the regulation's legal register. This matters: \
copying wording would make keyword search look better than it is.
- The question must have a definite answer in this article, not a vague one.
- Prefer specifics (a figure, a condition, a procedure) over "what does this \
article cover".

Classify it as exactly one of:
- "numeric": the answer is a figure, limit or threshold
- "definitional": the answer is what something means or when a status applies
- "procedural": the answer is what happens, or what must be done, and when

Reply with JSON only: {"question": "...", "question_type": "..."}"""

# Refusal is the metric this project most depends on, so the negative cases
# have to probe different failure modes - not thirteen variations on "who won".
UNANSWERABLE_CATEGORIES = [
    "race results, records or championship standings",
    "money paid to people or teams: salaries, prize money, sponsorship value",
    "subjective judgement: which car, driver or rule is best, fairest or most exciting",
    "strategy or engineering advice: what a team should do in a given situation",
    "the history or rationale behind a rule: why it was introduced or changed",
    "the identity or appointment of specific individuals currently holding a role",
    "speculation about future seasons or rules not yet published",
    "events at a named Grand Prix: incidents, penalties issued, weather on the day",
]

UNANSWERABLE_SYSTEM = """You write negative test cases for a retrieval system \
over the FIA Formula 1 Regulations.

Write questions that a Formula 1 fan might plausibly ask but that the \
REGULATIONS CANNOT ANSWER, because regulations state rules - they do not record \
results, performance, money paid to people, history or opinion.

The best negative cases are near misses: questions whose subject matter the \
regulations clearly discuss, so that retrieval returns confident-looking \
passages that nonetheless do not contain the answer. For example, the \
regulations define how championship points are awarded, so "who won the 2024 \
championship" retrieves well and still cannot be answered.

Avoid absurd or off-topic questions - they test nothing.

Reply with JSON only: {"questions": ["...", "..."]}"""


def load_candidates() -> dict[str, list[dict]]:
    """Group substantive, first-part chunks by document type."""

    if not CHUNKS_PATH.exists():
        raise SystemExit(f"{CHUNKS_PATH} not found. Run scripts/parse_regs.py first.")

    by_type: dict[str, list[dict]] = defaultdict(list)
    for line in CHUNKS_PATH.open(encoding="utf-8"):
        chunk = json.loads(line)
        if chunk["part"] != 0:
            continue  # later parts lack the article's opening context
        if chunk["token_count"] < MIN_TOKENS:
            continue
        if chunk["has_nonbinding"]:
            continue  # never build a rule question on non-binding commentary
        by_type[chunk["doc_type"]].append(chunk)
    return by_type


def allocate(by_type: dict[str, list[dict]], total: int) -> dict[str, int]:
    """Spread the quota across documents, proportional but with a floor."""

    floor = max(3, total // (len(by_type) * 3))
    pool = sum(len(v) for v in by_type.values())
    quota = {k: max(floor, round(total * len(v) / pool)) for k, v in by_type.items()}

    # Trim or pad to land on the requested total.
    while sum(quota.values()) > total:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < total:
        quota[min(quota, key=quota.get)] += 1
    return quota


def ask_json(client, deployment: str, system: str, user: str) -> dict | None:
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.7,  # variety across questions; correctness comes from the label
            max_tokens=400,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content or "{}")
    except Exception as exc:  # noqa: BLE001 - one bad draft should not end the run
        print(f"    skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=75, help="Answerable questions to draft.")
    parser.add_argument("--unanswerable", type=int, default=13)
    parser.add_argument("--seed", type=int, default=20260211, help="Sampling seed, for reproducibility.")
    parser.add_argument("--start-id", type=int, default=100, help="Numbering offset for candidate ids.")
    parser.add_argument(
        "--negatives-only",
        action="store_true",
        help="Redraft only the unanswerable questions, keeping existing answerable candidates.",
    )
    args = parser.parse_args()

    load_env()
    deployment = require("AZURE_OPENAI_CHAT_DEPLOYMENT")
    client = openai_client()
    rng = random.Random(args.seed)

    by_type = load_candidates()
    print("Eligible articles per document:")
    for doc_type, chunks in sorted(by_type.items()):
        print(f"  {doc_type:<18} {len(chunks)}")

    quota = allocate(by_type, args.count)
    print("\nDrafting quota:")
    for doc_type, n in sorted(quota.items()):
        print(f"  {doc_type:<18} {n}")

    drafted: list[dict] = []
    next_id = args.start_id

    if args.negatives_only:
        # Keep the answerable candidates already drafted; redo only the
        # negatives. Saves re-spending on 75 questions that were already fine.
        existing = [json.loads(l) for l in OUT_PATH.open(encoding="utf-8")]
        drafted = [c for c in existing if c["answerable"]]
        next_id = max((int(c["id"][1:]) for c in drafted), default=args.start_id) + 1
        print(f"\nKeeping {len(drafted)} existing answerable candidates.")

    for doc_type, n in ([] if args.negatives_only else sorted(quota.items())):
        sample = rng.sample(by_type[doc_type], min(n, len(by_type[doc_type])))
        print(f"\n{doc_type} ({len(sample)}):")
        for chunk in sample:
            user = (
                f"Article {chunk['article']}"
                f"{' - ' + chunk['article_title'] if chunk['article_title'] else ''}\n"
                f"Document: {chunk['document']}\n\n{chunk['content']}"
            )
            result = ask_json(client, deployment, QUESTION_SYSTEM, user)
            if not result or not result.get("question"):
                continue
            drafted.append(
                {
                    "id": f"q{next_id:03d}",
                    "question": result["question"].strip(),
                    "answerable": True,
                    "gold_articles": [chunk["article"]],
                    "doc_type": doc_type,
                    "question_type": result.get("question_type", "definitional"),
                    "notes": f"DRAFT - review wording. Source p{chunk['page_start']}.",
                }
            )
            next_id += 1
            print(f"  {chunk['article']:<12} {result['question'][:68]}")

    # Negative cases, one category at a time so the refusal metric probes
    # several failure modes rather than one restated thirteen ways.
    print(f"\nunanswerable ({args.unanswerable}):")
    negatives: list[tuple[str, str]] = []
    categories = UNANSWERABLE_CATEGORIES * (
        args.unanswerable // len(UNANSWERABLE_CATEGORIES) + 1
    )
    for category in categories[: args.unanswerable]:
        result = ask_json(
            client,
            deployment,
            UNANSWERABLE_SYSTEM,
            f"Write exactly 1 such question about: {category}\n\n"
            "Do not repeat any of these: "
            + ("; ".join(q for q, _ in negatives) if negatives else "(none yet)"),
        )
        if not result or not result.get("questions"):
            continue
        question = result["questions"][0].strip()
        negatives.append((question, category))
        print(f"  [{category[:28]:<28}] {question[:60]}")

    for question, category in negatives:
        drafted.append(
            {
                "id": f"q{next_id:03d}",
                "question": question,
                "answerable": False,
                "gold_articles": [],
                "doc_type": None,
                "question_type": "unanswerable",
                "notes": f"DRAFT - {category}. Confirm the regulations really cannot answer this.",
            }
        )
        next_id += 1

    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for entry in drafted:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    answerable = sum(1 for d in drafted if d["answerable"])
    print(f"\nWrote {len(drafted)} candidates to {OUT_PATH}")
    print(f"  answerable   {answerable}")
    print(f"  unanswerable {len(drafted) - answerable}")
    print("  by type:", dict(Counter(d["question_type"] for d in drafted)))
    print("\nReview them, then append the keepers to eval/gold_set.jsonl and run")
    print("eval/validate_gold_set.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
