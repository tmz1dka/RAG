#!/usr/bin/env python3
"""Create the Azure AI Search index for the FIA regulations corpus.

The schema exists to make citations possible. The portal's "Import and
vectorize data" wizard produces `chunk_id / parent_id / chunk / title /
text_vector`, which can only ever cite a filename. Here every chunk carries its
section, article number, page range, document issue and revision date, so an
answer can say exactly which rule in which published issue it came from.

Field naming note: `content` and `content_vector` are chosen to match the
auto-detection candidate lists already in app.py, so the CLI resolves them
without needing AZURE_SEARCH_*_FIELD overrides.
"""

from __future__ import annotations

import argparse
import sys

from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)

from _common import load_env, require, search_index_client

EMBEDDING_DIMENSIONS = 1536  # text-embedding-3-small and ada-002 both emit 1536
VECTOR_PROFILE = "regs-hnsw-profile"
VECTOR_ALGORITHM = "regs-hnsw"


def build_index(name: str) -> SearchIndex:
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        # Provenance: which document, which published issue.
        SearchableField(name="document", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="section", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="doc_type", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="season", type=SearchFieldDataType.Int32, filterable=True, facetable=True),
        SimpleField(name="issue", type=SearchFieldDataType.Int32, filterable=True, facetable=True),
        SimpleField(name="revision_date", type=SearchFieldDataType.String, filterable=True),
        # The citation anchor. Searchable so "Article B1.8.6" matches as keyword.
        SearchableField(name="article", type=SearchFieldDataType.String, filterable=True, sortable=True),
        SearchableField(name="article_title", type=SearchFieldDataType.String),
        SimpleField(name="page_start", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(name="page_end", type=SearchFieldDataType.Int32),
        SimpleField(name="part", type=SearchFieldDataType.Int32),
        SimpleField(name="token_count", type=SearchFieldDataType.Int32),
        # Derived from the FIA's own colour legend - see scripts/parse_regs.py.
        SimpleField(name="changed_in_issue", type=SearchFieldDataType.Boolean, filterable=True, facetable=True),
        SimpleField(name="has_nonbinding", type=SearchFieldDataType.Boolean, filterable=True, facetable=True),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name=VECTOR_PROFILE,
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name=VECTOR_ALGORITHM)],
        profiles=[
            VectorSearchProfile(
                name=VECTOR_PROFILE, algorithm_configuration_name=VECTOR_ALGORITHM
            )
        ],
    )

    # No semantic configuration: the semantic ranker is not available on the
    # Free tier, and app.py already falls back cleanly when it is absent.
    return SearchIndex(name=name, fields=fields, vector_search=vector_search)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete the index first. Destroys all indexed documents.",
    )
    args = parser.parse_args()

    load_env()
    name = require("AZURE_SEARCH_INDEX")
    client = search_index_client()

    existing = {idx.name for idx in client.list_indexes()}
    print(f"Target index: {name}")
    print(f"Existing indexes: {', '.join(sorted(existing)) or '(none)'}")

    if name in existing:
        if not args.recreate:
            print(
                f"\n'{name}' already exists. Re-run with --recreate to rebuild it, "
                "or run scripts/ingest.py to (re)load documents into it."
            )
            return 0
        print(f"\nDeleting '{name}' ...")
        client.delete_index(name)

    client.create_index(build_index(name))
    print(f"Created '{name}' with {len(build_index(name).fields)} fields, "
          f"{EMBEDDING_DIMENSIONS}-dim vectors (HNSW).")
    print("\nNext: scripts/ingest.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
