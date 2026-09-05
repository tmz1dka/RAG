# Olympics 2026 RAG Assistant

A Retrieval-Augmented Generation (RAG) project focused on the **2026 Winter Olympics in Italy (Milano Cortina 2026)**.

The app takes a question, retrieves relevant chunks from Azure AI Search, and asks Azure OpenAI to answer using only that retrieved context.

## Why I built this

I wanted a practical RAG project that is easy to explain and easy to demo on GitHub.

Olympics information changes over time and is spread across many pages (venues, schedules, ceremonies, relay updates). A RAG setup helps keep answers grounded in your indexed sources instead of relying on model memory.

## Why this is useful

- It gives source-grounded answers with visible citations.
- It is a good real-world template for "chat with your documents."
- It can be expanded later (more documents, better chunking, UI, evaluation).

## Azure resources used

This project uses three Azure services:

1. `Azure OpenAI`
   - Endpoint and key
   - One chat deployment for answer generation
   - One embedding deployment for vector search
2. `Azure AI Search`
   - Vector-capable index containing Olympics document chunks
   - Hybrid retrieval (keyword + vector)
3. `Azure Storage (Blob)`
   - Stores the original PDF files used as source material

## OpenAI deployments used

Configured via `.env`:

- `AZURE_OPENAI_CHAT_DEPLOYMENT` -> chat model deployment name
- `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` -> embedding model deployment name

The app calls deployment names directly (as required by Azure OpenAI).

## Environment variables

Required:

- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_CHAT_DEPLOYMENT`
- `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`
- `AZURE_SEARCH_ENDPOINT`
- `AZURE_SEARCH_KEY`
- `AZURE_SEARCH_INDEX`

Optional but useful:

- `AZURE_OPENAI_API_VERSION` (default: `2024-10-21`)
- `AZURE_SEARCH_SEMANTIC_CONFIG`
- `AZURE_SEARCH_VECTOR_FIELD`
- `AZURE_SEARCH_CONTENT_FIELD`
- `AZURE_SEARCH_TITLE_FIELD`
- `AZURE_SEARCH_SOURCE_FIELD`
- `RAG_TOP_K`
- `RAG_MAX_CONTEXT_CHARS`
- `RAG_TEMPERATURE`
- `RAG_MAX_OUTPUT_TOKENS`

Storage-related (for data workflow):

- `AZURE_STORAGE_KEY`
- `AZURE_STORAGE_CONNECTION_STRING`
- `AZURE_STORAGE_CONTAINER`

## Project structure

```text
RAG assistant/
├── app.py
├── requirements.txt
├── .env.example  (template, committed)
└── .env          (your real values, local only)
```

## How it works

1. Load config from `.env`
2. Connect to Azure OpenAI and Azure AI Search
3. Detect index fields (vector/content/title/source) automatically
4. Embed the user question
5. Run hybrid search in Azure AI Search
6. Build a bounded context from top hits
7. Ask Azure OpenAI chat model to answer from context only
8. Print answer + source list

## Run locally

```bash
cd "RAG assistant"
cp .env.example .env   # then fill in your Azure values
python3 -m pip install -r requirements.txt
python3 app.py --query "Where will the opening ceremony be held?"
```

Interactive mode:

```bash
python3 app.py
```

## Example questions

- "Which cities are hosting events in Milano Cortina 2026?"
- "What sports are included in the 2026 Winter Olympics?"
- "What do we know about the torch relay route?"
- "What details are available about the opening ceremony?"

## Notes

- Keep `.env` out of version control.
- If your index field names are custom, set the `AZURE_SEARCH_*_FIELD` overrides.
- If semantic config is not set in your search index, leave `AZURE_SEARCH_SEMANTIC_CONFIG` empty.

