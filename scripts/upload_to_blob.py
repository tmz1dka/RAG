#!/usr/bin/env python3
"""Upload the downloaded regulation PDFs to Azure Blob Storage.

Blob is the system of record for the source documents: the PDFs are FIA
copyright and so are not committed, and storing them here means the corpus can
be rebuilt without re-fetching from fia.com (whose URLs change when a new issue
is published).

Chunking and embedding are done in Python rather than by an Azure indexer, so
this upload is deliberately just storage - nothing is triggered by it.
"""

from __future__ import annotations

import argparse
import json
import sys

from _common import DATA_DIR, blob_container_client, load_env

MANIFEST_PATH = DATA_DIR / "manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Re-upload even if the blob already matches."
    )
    args = parser.parse_args()

    load_env()

    if not MANIFEST_PATH.exists():
        print("No manifest. Run scripts/download_regs.py first.", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    container = blob_container_client()

    existing = {}
    try:
        for blob in container.list_blobs():
            existing[blob.name] = blob.size
    except Exception as exc:  # noqa: BLE001 - surface auth/404 plainly
        print(f"Could not list the container: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "Check AZURE_STORAGE_CONTAINER exists and the credentials are right.",
            file=sys.stderr,
        )
        return 1

    uploaded = 0
    for entry in manifest["documents"]:
        path = DATA_DIR / entry["local_name"]
        if not path.exists():
            print(f"  ! missing locally: {entry['local_name']}", file=sys.stderr)
            return 1

        if (
            not args.force
            and entry["local_name"] in existing
            and existing[entry["local_name"]] == entry["bytes"]
        ):
            print(f"  = {entry['local_name']} (already uploaded)")
            continue

        with path.open("rb") as handle:
            container.upload_blob(
                name=entry["local_name"],
                data=handle,
                overwrite=True,
                metadata={
                    "section": entry["section"],
                    "doc_type": entry["doc_type"],
                    "season": str(entry["season"]),
                    "issue": str(entry["issue"]),
                    "revision_date": entry["revision_date"],
                    "sha256": entry["sha256"],
                },
            )
        uploaded += 1
        print(f"  ↑ {entry['local_name']} ({entry['bytes'] / 1_048_576:.1f} MB)")

    # Keep the manifest beside the PDFs so the container is self-describing.
    container.upload_blob(
        name="manifest.json", data=MANIFEST_PATH.read_bytes(), overwrite=True
    )

    print(f"\n{uploaded} uploaded, {len(manifest['documents']) - uploaded} unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
