#!/usr/bin/env python3
"""Olympics 2026 RAG assistant (Azure OpenAI + Azure AI Search).

This script is intentionally small and practical:
- Reads credentials and deployment names from `.env`
- Retrieves relevant chunks from an Azure AI Search index
- Sends grounded context to an Azure OpenAI chat deployment
- Returns an answer with source references

It supports both single-shot queries and an interactive CLI loop.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.models import VectorizedQuery
    from openai import AzureOpenAI
except ImportError as exc:
    missing = str(exc).split()[-1].strip("'")
    print("Missing dependency:", missing)
    print(
        "Install required packages with:\n"
        "  pip install openai azure-search-documents azure-core"
    )
    raise SystemExit(1)


@dataclass
class AppConfig:
    """Runtime configuration loaded from environment variables."""

    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_openai_chat_deployment: str
    azure_openai_embedding_deployment: str
    azure_openai_api_version: str
    azure_search_endpoint: str
    azure_search_key: str
    azure_search_index: str
    azure_search_semantic_config: Optional[str]
    search_vector_field: Optional[str]
    search_content_field: Optional[str]
    search_title_field: Optional[str]
    search_source_field: Optional[str]
    default_top_k: int
    default_max_context_chars: int
    default_temperature: float
    default_max_output_tokens: int


@dataclass
class RetrievedChunk:
    """A normalized search hit used to build context and show sources."""

    content: str
    title: Optional[str]
    source: Optional[str]
    score: Optional[float]
    reranker_score: Optional[float]


def load_dotenv_if_present(dotenv_path: Path) -> None:
    """Load local `.env` file values into process env when present.

    Existing environment variables are not overwritten.
    """

    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def require_env(name: str) -> str:
    """Return a required env var value or raise a clear startup error."""

    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def load_config() -> AppConfig:
    """Build and validate app configuration from environment variables."""

    missing: list[str] = []
    required = [
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_CHAT_DEPLOYMENT",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
        "AZURE_SEARCH_ENDPOINT",
        "AZURE_SEARCH_KEY",
        "AZURE_SEARCH_INDEX",
    ]
    for name in required:
        if not os.getenv(name):
            missing.append(name)
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing required env vars: {joined}")

    return AppConfig(
        azure_openai_endpoint=require_env("AZURE_OPENAI_ENDPOINT"),
        azure_openai_api_key=require_env("AZURE_OPENAI_API_KEY"),
        azure_openai_chat_deployment=require_env("AZURE_OPENAI_CHAT_DEPLOYMENT"),
        azure_openai_embedding_deployment=require_env(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
        ),
        azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        azure_search_endpoint=require_env("AZURE_SEARCH_ENDPOINT"),
        azure_search_key=require_env("AZURE_SEARCH_KEY"),
        azure_search_index=require_env("AZURE_SEARCH_INDEX"),
        azure_search_semantic_config=(
            os.getenv("AZURE_SEARCH_SEMANTIC_CONFIG")
            or os.getenv("AZURE_SEARCH_SEMANTIC_CONFIGURATION")
        ),
        search_vector_field=os.getenv("AZURE_SEARCH_VECTOR_FIELD"),
        search_content_field=os.getenv("AZURE_SEARCH_CONTENT_FIELD"),
        search_title_field=os.getenv("AZURE_SEARCH_TITLE_FIELD"),
        search_source_field=os.getenv("AZURE_SEARCH_SOURCE_FIELD"),
        default_top_k=int(os.getenv("RAG_TOP_K", "5")),
        default_max_context_chars=int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000")),
        default_temperature=float(os.getenv("RAG_TEMPERATURE", "0.1")),
        default_max_output_tokens=int(os.getenv("RAG_MAX_OUTPUT_TOKENS", "700")),
    )


def _first_exact_match(field_names: list[str], candidates: list[str]) -> Optional[str]:
    """Find the first case-insensitive exact match from candidate names."""

    name_map = {name.lower(): name for name in field_names}
    for candidate in candidates:
        exact = name_map.get(candidate.lower())
        if exact:
            return exact
    return None


def _first_contains_match(
    field_names: list[str], candidates: list[str], exclude: Optional[set[str]] = None
) -> Optional[str]:
    """Find the first field containing any candidate token."""

    skip = {value.lower() for value in (exclude or set())}
    for name in field_names:
        lower = name.lower()
        if lower in skip:
            continue
        if any(token.lower() in lower for token in candidates):
            return name
    return None


class OlympicsRAG:
    """End-to-end RAG workflow: retrieval, grounding, and answer generation."""

    def __init__(self, cfg: AppConfig) -> None:
        """Initialize Azure clients and resolve index field mappings."""

        self.cfg = cfg
        self.openai_client = AzureOpenAI(
            azure_endpoint=cfg.azure_openai_endpoint,
            api_key=cfg.azure_openai_api_key,
            api_version=cfg.azure_openai_api_version,
        )
        credential = AzureKeyCredential(cfg.azure_search_key)
        self.search_client = SearchClient(
            endpoint=cfg.azure_search_endpoint,
            index_name=cfg.azure_search_index,
            credential=credential,
        )
        self.search_index_client = SearchIndexClient(
            endpoint=cfg.azure_search_endpoint,
            credential=credential,
        )
        self._resolve_index_fields()

    def _resolve_index_fields(self) -> None:
        """Auto-detect index fields so the app works with common schema variants."""

        index = self.search_index_client.get_index(self.cfg.azure_search_index)
        fields = index.fields
        field_names = [field.name for field in fields]
        vector_candidates = [
            "text_vector",
            "content_vector",
            "contentvector",
            "vector",
            "embedding",
            "embeddings",
        ]
        content_candidates = [
            "chunk",
            "content",
            "text",
            "page_content",
            "body",
            "document",
        ]
        title_candidates = ["title", "document_title", "name", "file_name", "filename"]
        source_candidates = [
            "source",
            "url",
            "metadata_storage_path",
            "filepath",
            "file_path",
            "file_name",
            "filename",
        ]

        vector_field = self.cfg.search_vector_field
        if not vector_field:
            for field in fields:
                dims = getattr(field, "vector_search_dimensions", None)
                if dims:
                    vector_field = field.name
                    break
            if not vector_field:
                vector_field = _first_exact_match(field_names, vector_candidates)
            if not vector_field:
                vector_field = _first_contains_match(field_names, vector_candidates)

        if not vector_field:
            raise ValueError(
                "Unable to detect vector field in your Azure AI Search index. "
                "Set AZURE_SEARCH_VECTOR_FIELD in .env."
            )

        content_field = self.cfg.search_content_field
        if not content_field:
            content_field = _first_exact_match(field_names, content_candidates)
        if not content_field:
            content_field = _first_contains_match(
                field_names, content_candidates, exclude={vector_field}
            )
        if not content_field:
            for field in fields:
                field_type = str(getattr(field, "type", "")).lower()
                searchable = bool(getattr(field, "searchable", False))
                if (
                    searchable
                    and "edm.string" in field_type
                    and field.name.lower() != vector_field.lower()
                ):
                    content_field = field.name
                    break

        if not content_field:
            raise ValueError(
                "Unable to detect content field in your Azure AI Search index. "
                "Set AZURE_SEARCH_CONTENT_FIELD in .env."
            )

        title_field = self.cfg.search_title_field or _first_exact_match(
            field_names, title_candidates
        )
        if not title_field:
            title_field = _first_contains_match(field_names, title_candidates)

        source_field = self.cfg.search_source_field or _first_exact_match(
            field_names, source_candidates
        )
        if not source_field:
            source_field = _first_contains_match(field_names, source_candidates)

        self.cfg.search_vector_field = vector_field
        self.cfg.search_content_field = content_field
        self.cfg.search_title_field = title_field
        self.cfg.search_source_field = source_field

    def _embed_query(self, query: str) -> list[float]:
        """Create query embedding with the configured Azure OpenAI deployment."""

        response = self.openai_client.embeddings.create(
            model=self.cfg.azure_openai_embedding_deployment,
            input=query,
        )
        return response.data[0].embedding

    def _search_hybrid(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Run hybrid retrieval (keyword + vector) against Azure AI Search."""

        embedding = self._embed_query(query)
        vector_query = VectorizedQuery(
            vector=embedding,
            fields=self.cfg.search_vector_field,
            k_nearest_neighbors=top_k,
        )

        select_fields = [self.cfg.search_content_field]
        if self.cfg.search_title_field:
            select_fields.append(self.cfg.search_title_field)
        if self.cfg.search_source_field:
            select_fields.append(self.cfg.search_source_field)

        kwargs: dict[str, Any] = {
            "search_text": query,
            "top": top_k,
            "select": list(dict.fromkeys(select_fields)),
            "vector_queries": [vector_query],
        }
        if self.cfg.azure_search_semantic_config:
            kwargs["query_type"] = "semantic"
            kwargs["semantic_configuration_name"] = (
                self.cfg.azure_search_semantic_config
            )

        try:
            results_iter = self.search_client.search(**kwargs)
        except TypeError:
            # Backward compatibility for some SDK versions.
            kwargs.pop("vector_queries", None)
            kwargs["vectors"] = [vector_query]
            results_iter = self.search_client.search(**kwargs)
        except Exception as exc:
            error_text = str(exc).lower()
            semantic_attempted = bool(self.cfg.azure_search_semantic_config)
            if semantic_attempted and ("semantic" in error_text or "configuration" in error_text):
                kwargs.pop("query_type", None)
                kwargs.pop("semantic_configuration_name", None)
                results_iter = self.search_client.search(**kwargs)
            else:
                raise

        hits: list[RetrievedChunk] = []
        for doc in results_iter:
            content = str(doc.get(self.cfg.search_content_field, "")).strip()
            if not content:
                continue
            title = (
                str(doc.get(self.cfg.search_title_field, "")).strip()
                if self.cfg.search_title_field
                else None
            )
            source = (
                str(doc.get(self.cfg.search_source_field, "")).strip()
                if self.cfg.search_source_field
                else None
            )
            score = doc.get("@search.score")
            reranker_score = doc.get("@search.reranker_score")
            hits.append(
                RetrievedChunk(
                    content=content,
                    title=title or None,
                    source=source or None,
                    score=float(score) if score is not None else None,
                    reranker_score=(
                        float(reranker_score) if reranker_score is not None else None
                    ),
                )
            )
        return hits

    @staticmethod
    def _squash_whitespace(text: str) -> str:
        """Normalize repeated whitespace for cleaner context packing."""

        return " ".join(text.split())

    def _build_context(self, hits: list[RetrievedChunk], max_chars: int) -> str:
        """Pack retrieved chunks into a bounded prompt context string."""

        sections: list[str] = []
        used = 0

        for idx, hit in enumerate(hits, start=1):
            title = hit.title or "Untitled"
            source = hit.source or "Unknown source"
            content = self._squash_whitespace(hit.content)

            block = (
                f"[{idx}]\n"
                f"Title: {title}\n"
                f"Source: {source}\n"
                f"Content: {content}\n"
            )
            if used + len(block) <= max_chars:
                sections.append(block)
                used += len(block)
                continue

            remaining = max_chars - used
            if remaining <= 120:
                break
            truncated = block[:remaining]
            sections.append(truncated)
            break

        return "\n".join(sections)

    def _generate_answer(self, question: str, context: str) -> str:
        """Generate a grounded answer from the retrieved context."""

        system_prompt = (
            "You are a helpful assistant for the 2026 Winter Olympics in Italy. "
            "Answer only from the provided context. "
            "If the context is insufficient, say you do not know. "
            "When you use facts, cite source blocks like [1], [2]."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Context:\n{context}\n\n"
            "Rules:\n"
            "- Do not invent facts.\n"
            "- Keep citations in the answer.\n"
            "- If unknown, state exactly what is missing."
        )

        response = self.openai_client.chat.completions.create(
            model=self.cfg.azure_openai_chat_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.cfg.default_temperature,
            max_tokens=self.cfg.default_max_output_tokens,
        )
        answer = response.choices[0].message.content or ""
        return answer.strip()

    def ask(
        self, question: str, top_k: Optional[int] = None, max_context_chars: Optional[int] = None
    ) -> tuple[str, list[RetrievedChunk]]:
        """Answer a user question and return both answer text and source hits."""

        query = question.strip()
        if not query:
            raise ValueError("Question cannot be empty.")

        k = top_k or self.cfg.default_top_k
        context_budget = max_context_chars or self.cfg.default_max_context_chars

        hits = self._search_hybrid(query, top_k=k)
        if not hits:
            return (
                "I could not find relevant documents in Azure AI Search for that question.",
                [],
            )

        context = self._build_context(hits, max_chars=context_budget)
        if not context:
            return ("I found documents, but they did not contain usable text content.", hits)

        answer = self._generate_answer(query, context)
        return answer, hits


def build_parser() -> argparse.ArgumentParser:
    """Define CLI options for one-shot and interactive usage."""

    parser = argparse.ArgumentParser(
        description="Olympics 2026 RAG assistant using Azure OpenAI + Azure AI Search."
    )
    parser.add_argument("--query", type=str, help="Single-shot question to answer.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve from search.",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=None,
        help="Character budget for retrieved context sent to the model.",
    )
    parser.add_argument(
        "--no-sources",
        action="store_true",
        help="Hide retrieved source list in output.",
    )
    return parser


def print_sources(hits: list[RetrievedChunk]) -> None:
    """Print source metadata for transparency and quick debugging."""

    if not hits:
        return
    print("\nSources:")
    for idx, hit in enumerate(hits, start=1):
        title = hit.title or "Untitled"
        source = hit.source or "Unknown source"
        if hit.score is None:
            score_text = "n/a"
        else:
            score_text = f"{hit.score:.4f}"
        print(f"[{idx}] {title} | {source} | score={score_text}")


def run_interactive(app: OlympicsRAG, top_k: Optional[int], max_context_chars: Optional[int]) -> int:
    """Start a simple terminal chat loop until user exits."""

    print("Olympics 2026 RAG assistant is ready.")
    print("Type your question, or type 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            return 0

        try:
            answer, hits = app.ask(
                question=question,
                top_k=top_k,
                max_context_chars=max_context_chars,
            )
            print("\nAssistant:", answer)
            print_sources(hits)
        except Exception as exc:
            print("\nError:", exc)


def main() -> int:
    """Program entrypoint for config loading, startup, and execution mode."""

    load_dotenv_if_present(Path(__file__).with_name(".env"))
    parser = build_parser()
    args = parser.parse_args()

    try:
        cfg = load_config()
        app = OlympicsRAG(cfg)
    except Exception as exc:
        print(f"Startup error: {exc}")
        return 1

    print(
        "Resolved index fields:",
        f"vector={cfg.search_vector_field},",
        f"content={cfg.search_content_field},",
        f"title={cfg.search_title_field or 'None'},",
        f"source={cfg.search_source_field or 'None'}",
    )

    if args.query:
        try:
            answer, hits = app.ask(
                question=args.query,
                top_k=args.top_k,
                max_context_chars=args.max_context_chars,
            )
            print("\nAssistant:", answer)
            if not args.no_sources:
                print_sources(hits)
        except Exception as exc:
            print(f"Error: {exc}")
            return 1
        return 0

    return run_interactive(app, args.top_k, args.max_context_chars)


if __name__ == "__main__":
    sys.exit(main())
