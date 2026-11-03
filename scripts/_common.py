"""Shared configuration and client construction for the ingestion scripts.

Reuses `load_dotenv_if_present` from app.py rather than reimplementing it, so
the CLI and the scripts read configuration the same way.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import load_dotenv_if_present  # noqa: E402  - needs the path set above


def load_env() -> None:
    """Populate os.environ from the project's .env, if present."""

    load_dotenv_if_present(ROOT / ".env")


def require(name: str) -> str:
    """Return a required environment variable or fail with a clear message."""

    value = os.getenv(name)
    if not value:
        raise SystemExit(
            f"Missing required environment variable: {name}\n"
            f"Set it in {ROOT / '.env'} (see .env.example)."
        )
    return value


def blob_container_client():
    """Build a container client, tolerating a key pasted where a connection string belongs.

    A real connection string contains `AccountKey=`. If what we have is just the
    account key, fall back to account-name + key, which is the common case when
    someone copies the key out of the portal.
    """

    from azure.storage.blob import BlobServiceClient

    container = require("AZURE_STORAGE_CONTAINER")
    conn = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")

    if "AccountKey=" in conn:
        service = BlobServiceClient.from_connection_string(conn)
    else:
        account = os.getenv("AZURE_STORAGE_ACCOUNT")
        key = os.getenv("AZURE_STORAGE_KEY") or conn
        if not account or not key:
            raise SystemExit(
                "Blob credentials incomplete. Either set a full "
                "AZURE_STORAGE_CONNECTION_STRING (it contains 'AccountKey='), or set "
                "both AZURE_STORAGE_ACCOUNT and AZURE_STORAGE_KEY."
            )
        service = BlobServiceClient(
            account_url=f"https://{account}.blob.core.windows.net", credential=key
        )

    return service.get_container_client(container)


def openai_client():
    """Build the Azure OpenAI client used for embeddings."""

    from openai import AzureOpenAI

    return AzureOpenAI(
        azure_endpoint=require("AZURE_OPENAI_ENDPOINT"),
        api_key=require("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    )


def search_index_client():
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents.indexes import SearchIndexClient

    return SearchIndexClient(
        endpoint=require("AZURE_SEARCH_ENDPOINT"),
        credential=AzureKeyCredential(require("AZURE_SEARCH_KEY")),
    )


def search_client():
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient

    return SearchClient(
        endpoint=require("AZURE_SEARCH_ENDPOINT"),
        index_name=require("AZURE_SEARCH_INDEX"),
        credential=AzureKeyCredential(require("AZURE_SEARCH_KEY")),
    )
