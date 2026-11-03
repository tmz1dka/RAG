#!/usr/bin/env python3
"""Validate the gold evaluation set before it is used to measure anything.

Every number the evaluation produces is measured against this file, so a typo
in a labelled article would not fail loudly - it would quietly score as a
retrieval miss and make the system look worse than it is. This checks each
labelled article actually exists in the index, and reports whether the set's
composition matches the evaluation design (size, unanswerable share, spread
across documents and question types).

Run it after every editing session:

    python eval/validate_gold_set.py
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _common import load_env, require  # noqa: E402

GOLD_PATH = Path(__file__).resolve().parent / "gold_set.jsonl"

# Design targets from the evaluation plan.
TARGET_MIN_QUESTIONS = 80
TARGET_MAX_QUESTIONS = 100
TARGET_UNANSWERABLE_LOW = 0.10
TARGET_UNANSWERABLE_HIGH = 0.20

REQUIRED_KEYS = {
    "id",
    "question",
    "answerable",
    "gold_articles",
    "doc_type",
    "question_type",
}
VALID_DOC_TYPES = {
    "general",
    "sporting",
    "technical",
    "financial_teams",
    "financial_pu",
    "operational",
    None,
}
VALID_QUESTION_TYPES = {
    "definitional",
    "numeric",
    "procedural",
    "cross_reference",
    "unanswerable",
}


def fetch_indexed_articles() -> dict[str, set[str]]:
    """Return every article number in the index, grouped by doc_type.

    Two requests rather than one per label, so validation stays fast as the
    gold set grows.
    """

    endpoint = require("AZURE_SEARCH_ENDPOINT").rstrip("/")
    index = require("AZURE_SEARCH_INDEX")
    key = require("AZURE_SEARCH_KEY")

    by_doc_type: dict[str, set[str]] = {}
    skip = 0
    while True:
        query = urllib.parse.urlencode(
            {
                "api-version": "2024-07-01",
                "search": "*",
                "$select": "article,doc_type",
                "$top": "1000",
                "$skip": str(skip),
            }
        )
        request = urllib.request.Request(
            f"{endpoint}/indexes/{index}/docs?{query}", headers={"api-key": key}
        )
        payload = json.load(urllib.request.urlopen(request))
        rows = payload.get("value", [])
        if not rows:
            break
        for row in rows:
            by_doc_type.setdefault(row["doc_type"], set()).add(row["article"])
        skip += len(rows)
        if len(rows) < 1000:
            break

    return by_doc_type


def load_gold(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found.")
    entries = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            entries.append({"_line": lineno, **json.loads(line)})
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{lineno}: invalid JSON - {exc}")
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip the index lookup; check only schema and composition.",
    )
    args = parser.parse_args()

    load_env()
    entries = load_gold(GOLD_PATH)
    errors: list[str] = []
    warnings: list[str] = []

    # --- schema and internal consistency -------------------------------
    seen_ids: set[str] = set()
    seen_questions: dict[str, str] = {}

    for entry in entries:
        where = f"line {entry['_line']}"
        missing = REQUIRED_KEYS - entry.keys()
        if missing:
            errors.append(f"{where}: missing key(s) {sorted(missing)}")
            continue

        if entry["id"] in seen_ids:
            errors.append(f"{where}: duplicate id {entry['id']!r}")
        seen_ids.add(entry["id"])

        normalised = " ".join(entry["question"].lower().split())
        if normalised in seen_questions:
            warnings.append(
                f"{where}: question duplicates {seen_questions[normalised]}"
            )
        seen_questions[normalised] = entry["id"]

        if not str(entry["question"]).strip().endswith("?"):
            warnings.append(f"{where}: question does not end with '?'")

        if entry["doc_type"] not in VALID_DOC_TYPES:
            errors.append(f"{where}: unknown doc_type {entry['doc_type']!r}")
        if entry["question_type"] not in VALID_QUESTION_TYPES:
            errors.append(f"{where}: unknown question_type {entry['question_type']!r}")

        if not isinstance(entry["gold_articles"], list):
            errors.append(f"{where}: gold_articles must be a list")
            continue

        # The answerable flag and the labels have to agree, or the refusal
        # metric measures nothing.
        if entry["answerable"] and not entry["gold_articles"]:
            errors.append(f"{where}: answerable but no gold_articles")
        if not entry["answerable"]:
            if entry["gold_articles"]:
                errors.append(f"{where}: unanswerable but gold_articles given")
            if entry["question_type"] != "unanswerable":
                warnings.append(
                    f"{where}: unanswerable but question_type is "
                    f"{entry['question_type']!r}"
                )

    # --- do the labelled articles exist? -------------------------------
    if not args.offline and not errors:
        print("Fetching indexed article numbers ...")
        try:
            by_doc_type = fetch_indexed_articles()
        except Exception as exc:  # noqa: BLE001 - report and fall back
            warnings.append(f"could not reach the index ({type(exc).__name__}); "
                            "article existence not checked")
            by_doc_type = {}

        if by_doc_type:
            all_articles = set().union(*by_doc_type.values())
            print(
                f"  {len(all_articles)} distinct articles across "
                f"{len(by_doc_type)} documents\n"
            )
            for entry in entries:
                where = f"line {entry['_line']}"
                for article in entry.get("gold_articles", []):
                    if article not in all_articles:
                        errors.append(
                            f"{where}: article {article!r} is not in the index "
                            "(typo, or wrong issue)"
                        )
                    elif (
                        entry["doc_type"]
                        # cross_reference questions span documents by design,
                        # so a label outside the stated doc_type is expected.
                        and entry["question_type"] != "cross_reference"
                        and entry["doc_type"] in by_doc_type
                        and article not in by_doc_type[entry["doc_type"]]
                    ):
                        warnings.append(
                            f"{where}: article {article!r} exists but not in "
                            f"doc_type {entry['doc_type']!r}"
                        )

    # --- composition against the evaluation design ---------------------
    total = len(entries)
    unanswerable = sum(1 for e in entries if not e.get("answerable", True))
    share = unanswerable / total if total else 0.0

    print(f"{'QUESTIONS':<22} {total}")
    print(f"{'  answerable':<22} {total - unanswerable}")
    print(f"{'  unanswerable':<22} {unanswerable}  ({share:.0%})")

    print(f"\n{'BY DOCUMENT':<22}")
    for doc_type, count in Counter(
        e.get("doc_type") or "(unanswerable)" for e in entries
    ).most_common():
        print(f"  {doc_type:<20} {count}")

    print(f"\n{'BY QUESTION TYPE':<22}")
    for qtype, count in Counter(
        e.get("question_type", "?") for e in entries
    ).most_common():
        print(f"  {qtype:<20} {count}")

    if total < TARGET_MIN_QUESTIONS:
        warnings.append(
            f"only {total} questions; the plan targets "
            f"{TARGET_MIN_QUESTIONS}-{TARGET_MAX_QUESTIONS}. Rates computed now "
            "will have very wide confidence intervals."
        )
    if total and not TARGET_UNANSWERABLE_LOW <= share <= TARGET_UNANSWERABLE_HIGH:
        warnings.append(
            f"unanswerable share is {share:.0%}; the plan targets "
            f"{TARGET_UNANSWERABLE_LOW:.0%}-{TARGET_UNANSWERABLE_HIGH:.0%}"
        )

    print()
    for warning in warnings:
        print(f"WARN  {warning}")
    for error in errors:
        print(f"ERROR {error}", file=sys.stderr)

    if errors:
        print(f"\n{len(errors)} error(s). Fix these before running the evaluation.")
        return 1
    print(f"Valid. {len(warnings)} warning(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
