#!/usr/bin/env python3
"""Embed the parsed regulation chunks and load them into Azure AI Search.

Idempotent: documents are keyed on the deterministic chunk id from
parse_regs.py, so re-running replaces rather than duplicates. That matters
because the evaluation sweeps chunk size, which means re-ingesting the whole
corpus several times.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from _common import DATA_DIR, load_env, openai_client, require, search_client

CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

EMBED_BATCH = 64      # inputs per embeddings request
UPLOAD_BATCH = 500    # documents per index upload (service limit is 1000)

INDEX_FIELDS = (
    "id", "document", "section", "doc_type", "season", "issue", "revision_date",
    "article", "article_title", "page_start", "page_end", "part", "token_count",
    "changed_in_issue", "has_nonbinding", "content",
)


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run scripts/parse_regs.py first.")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def embed_batch(client, deployment: str, texts: list[str], retries: int = 5) -> list[list[float]]:
    """Embed a batch, backing off on throttling rather than failing the run."""

    delay = 2.0
    for attempt in range(retries):
        try:
            response = client.embeddings.create(model=deployment, input=texts)
            return [item.embedding for item in response.data]
        except Exception as exc:  # noqa: BLE001 - retry only on rate limiting
            message = str(exc).lower()
            throttled = "429" in message or "rate limit" in message or "timeout" in message
            if not throttled or attempt == retries - 1:
                raise
            print(f"    throttled, retrying in {delay:.0f}s ...", file=sys.stderr)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Ingest only the first N chunks.")
    parser.add_argument("--dry-run", action="store_true", help="Embed nothing; just report.")
    args = parser.parse_args()

    load_env()
    chunks = load_chunks(CHUNKS_PATH)
    if args.limit:
        chunks = chunks[: args.limit]

    deployment = require("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    total_tokens = sum(c["token_count"] for c in chunks)
    print(f"{len(chunks)} chunks, {total_tokens:,} tokens to embed")
    print(f"Embedding deployment: {deployment}")
    print(f"Target index: {require('AZURE_SEARCH_INDEX')}")

    if args.dry_run:
        print("\n--dry-run: nothing sent.")
        return 0

    oai = openai_client()
    search = search_client()

    documents: list[dict] = []
    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start : start + EMBED_BATCH]
        vectors = embed_batch(oai, deployment, [c["content"] for c in batch])
        if len(vectors) != len(batch):
            raise SystemExit(
                f"embedding count mismatch: asked {len(batch)}, got {len(vectors)}"
            )
        for chunk, vector in zip(batch, vectors):
            doc = {field: chunk.get(field) for field in INDEX_FIELDS}
            doc["content_vector"] = vector
            documents.append(doc)
        print(f"  embedded {min(start + EMBED_BATCH, len(chunks))}/{len(chunks)}", end="\r")

    print(f"\nEmbedded {len(documents)} chunks. Uploading ...")

    failures: list[str] = []
    for start in range(0, len(documents), UPLOAD_BATCH):
        batch = documents[start : start + UPLOAD_BATCH]
        for result in search.merge_or_upload_documents(documents=batch):
            if not result.succeeded:
                failures.append(f"{result.key}: {result.error_message}")
        print(f"  uploaded {min(start + UPLOAD_BATCH, len(documents))}/{len(documents)}", end="\r")

    print()
    if failures:
        print(f"{len(failures)} document(s) failed:", file=sys.stderr)
        for line in failures[:10]:
            print(f"  {line}", file=sys.stderr)
        return 1

    print(f"Indexed {len(documents)} documents successfully.")
    print("\nNext: python app.py --query \"What are the track limits rules?\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
