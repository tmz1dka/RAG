# FIA Formula 1 Regulations Assistant

Ask questions about the 2026 Formula 1 rulebook and get answers that **cite the
article they came from** — or a refusal when the regulations do not cover the
question.

Built on Azure OpenAI and Azure AI Search over the six published FIA regulation
documents (553 pages), with article-level chunking and a measured evaluation
suite.

```
$ python app.py --query "What are the rules on track limits?"

Drivers must make every reasonable effort to use the track at all times and may
not leave the track without a justifiable reason. A driver is judged to have left
the track if no part of the car remains in contact with it; the white lines
defining the track edges are part of the track, but the kerbs are not
[Article B1.8.6].

Should a car leave the track it may re-join only when safe to do so and without
gaining a lasting advantage [Article B1.8.6].

Sources:
[1] Section B [Sporting], Art. B1.8.6, p.13, Iss 09 | score=0.0331
[2] Section B [Sporting], Art. B1.1.4, p.4,  Iss 09 | score=0.0315
[3] Section B [Sporting], Art. B1.8.7, p.13, Iss 09 | score=0.0240
```

## Results

Measured on a 102-question gold set, every rate with a bootstrap 95% confidence
interval. At this sample size a rate is only good to roughly ±10 points, so a
bare percentage would imply precision the data does not support.

**Retrieval** — does the article that answers the question appear in the top 5?

| Mode | Hit@5 | MRR |
|---|---|---|
| Keyword only (BM25) | 75.3%  [65.9, 84.7] | 0.630 [0.539, 0.721] |
| **Vector only** | **98.8%**  [96.5, 100] | **0.848** [0.787, 0.903] |
| Hybrid (keyword + vector) | 98.8%  [96.5, 100] | 0.829 [0.769, 0.885] |
| Hybrid + semantic reranker | not measured — needs a paid Search tier | |

**Answering**

| Metric | Result |
|---|---|
| Answers fully grounded in retrieved text | 95.3%  [90.6, 98.8] |
| Answers containing an unsupported central claim | **0%** |
| Refuses questions the regulations cannot answer | **100%**  [100, 100] |
| Wrongly refuses answerable questions | 3.5%  [0, 8.2] |
| Citation precision (cited article supports the claim) | **99.2%**  [97.7, 100] |
| Answers whose every citation holds up | 98.7%  [96.0, 100] |
| Fabricated citations | 1 of 167 (0.6%) |

**Accuracy against context size and cost** — one query per k, not one query sliced.

| k | Hit@k | MRR | Context tokens | USD / 1k queries |
|---|---|---|---|---|
| 1 | 75.3% [65.9, 83.5] | 0.753 | 204 | $0.08 |
| 3 | 94.1% [88.2, 98.8] | **0.833** | 600 | $0.24 |
| 5 | 98.8% [96.5, 100] | 0.829 | 992 | $0.40 |
| 10 | 100% [100, 100] | 0.814 | 2,015 | $0.81 |
| 20 | 100% [100, 100] | 0.808 | 4,137 | $1.65 |

MRR peaks at **k=3** — beyond it, extra passages add context cost and dilute
ranking without finding anything new. Going from k=5 to k=10 buys 1.2 points of
Hit@k for double the tokens.

**Latency and cost** — 25 queries, sequential and uncached, since concurrency
distorts per-request latency under a shared rate limit.

| Stage | p50 | p95 |
|---|---|---|
| Embed | 0.23s | 0.62s |
| Search | 0.44s | 1.05s |
| Generate | 1.99s | 5.41s |
| **Total** | **2.75s** | **6.47s** |

**$0.00061 per query** ($0.61 per 1,000), at 937 input and 145 output tokens.
Generation dominates both latency and cost; retrieval is ~25% of wall time.
Token prices are constants in `eval/run_eval.py` — verify against current Azure
rates before quoting them.

**Read these honestly.** Vector retrieval at 98.8% is not evidence of a
near-perfect system — it is evidence that the gold set is too easy. Most
questions were drafted from an article's own text, so they echo its vocabulary
and the embedding sits almost on top of the passage. The keyword/vector gap is
the informative part; that hybrid does not beat vector is a further sign the
questions are not hard enough. `eval/review_queue.py` ranks the questions most
affected, and rewriting them is ongoing work.

## How it works

```mermaid
flowchart LR
    A[FIA PDFs<br/>6 sections, 553pp] --> B[Blob Storage]
    A --> C[parse_regs.py<br/>article-aware chunking]
    C --> D[2,330 chunks<br/>365k tokens]
    D --> E[text-embedding-3-small<br/>1536-dim]
    E --> F[(Azure AI Search<br/>HNSW + BM25)]
    G[Question] --> F
    F --> H[Top-k chunks<br/>+ article metadata]
    H --> I[gpt-4.1-mini<br/>grounded prompt]
    I --> J[Answer + article citations]
```

1. **Download** the published PDFs, recording issue number, revision date and
   SHA-256 per file. The FIA revises constantly — Section C reached **Issue 21**
   during 2026 alone — so a citation is only meaningful against a known issue.
2. **Parse** into article-aware chunks. Every chunk carries its section, article
   number, page and issue.
3. **Embed and index** into Azure AI Search with both a vector field and a
   searchable text field, enabling keyword, vector or hybrid retrieval.
4. **Answer** from retrieved context only, citing article numbers, and refuse
   when the regulations do not cover the question.

### Why chunking is the hard part

Split a regulation at an arbitrary character count and you return half a rule
with no way to say which rule it was. Chunking follows document structure
instead, which the FIA's layout makes possible: article numbers sit in a left
gutter at x≈42, body text at x≈92, page furniture outside the y-band 40–780.

Three things that are easy to get wrong and that matter:

**Colour is semantic.** Each document's first page defines a legend. Pink text
is regulation **changed in the current issue**; green is explicitly *"non-binding
and non-regulatory"*. Those survive PDF extraction, so chunks are flagged
accordingly — 230 changed, 43 containing non-binding text. Indexing green text
as if it were a rule would have the assistant cite commentary as regulation.

**Sparse tables lose their columns.** Plain text extraction drops blank cells, so
the points table's 6th-place row read `6th 4 6 8` — four columns collapsed to
three, with no way to tell which column the `4` belonged to. Tables are extracted
structurally, blanks marked, and columns split by merged headers coalesced:

```
Position | Points
         | Col. 1 | Col. 2 | Col. 3 | Col. 4
         | ≥ 2L   | ≥25%   | ≥50%   | ≥75%
1st      | 6      | 13     | 19     | 25
6th      | (blank)| 4      | 6      | 8
```

**Article numbers repeat.** Section B's appendices restate article numbers with
different text for alternative session formats — B2.5.2 appears on pages 24, 95
and 100 — and B1.5.11 is *two different articles on the same page*. Chunk ids
include page and an occurrence counter, and the parser fails loudly on any
duplicate rather than silently overwriting regulation text.

Definitions appendices are parsed per defined term, so each is citable
individually, e.g. `App.D1 — "Excluded Bonus Maximum Amount"`.

Parser output is checked against the source PDFs by numeric coverage: **85.0%**
of numeric literals in the PDFs appear in the chunks, up from 81.4% before these
fixes. The remainder is page numbers, contents entries and footer dates.

## Evaluation

```bash
python eval/validate_gold_set.py          # schema + every label exists in the index
python eval/run_eval.py --tests 1,3,4,5,6,7   # all implemented tests
python eval/review_queue.py               # questions most in need of rewording
```

Design decisions worth knowing:

- **Questions are generated from article text, never by querying the retrieval
  system.** Generating from retrieval would be circular — selecting for
  questions the system already answers, and inflating Hit@5.
- **Answers are generated through the real application class**, not a
  reimplementation, so the numbers describe what the CLI actually does.
- **Refusal is paired with false-refusal.** Without it, a system that refuses
  everything would score 100%.
- **The top-k sweep issues one query per k**, not one query at max(k) sliced
  down. Hybrid fusion depends on how many vector neighbours were requested, so a
  top-20 result cut to 5 is not what the system returns when asked for 5 —
  slicing understated Hit@5 by 8 points.
- **Latency is measured sequentially and uncached**, because concurrency
  distorts per-request latency under a shared rate limit and a cached answer
  measures nothing.
- **Citation precision separates fabrication from lack of support.** A citation
  naming an article that was never retrieved is a different failure from one
  naming a real passage that does not say what the answer claims; an article the
  retrieved text itself cross-references is neither.
- **Unmatched judge verdicts are excluded and counted**, never scored as
  failures. Scoring them as unsupported once turned a 99% result into 9%.
- **Results cache on question text and corpus fingerprint**, so editing a
  question or reparsing the corpus invalidates exactly what it should.
- Judge verdicts export to `eval/results/handcheck.jsonl` for manual agreement
  checking — an LLM judge is only worth quoting once it agrees with a human on a
  sample.

## Setup

Requires an Azure subscription with Azure OpenAI, Azure AI Search and a storage
account.

```bash
python3.13 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
cp .env.example .env     # then fill in your Azure values
```

```bash
python scripts/download_regs.py     # fetch the PDFs (not committed; FIA copyright)
python scripts/upload_to_blob.py    # store the sources
python scripts/parse_regs.py        # chunk them
python scripts/create_index.py      # build the index
python scripts/ingest.py            # embed and load
```

```bash
python app.py --query "What is the cost cap?" --doc-type financial_teams
python app.py                       # interactive
```

`--doc-type` restricts retrieval to one section; `--article B1.8` restricts to an
article prefix.

## Limitations

- **The gold set is too easy**, as described above. The headline retrieval
  numbers will fall — and become more honest — as questions are rewritten.
- **The LLM judge is unvalidated.** Groundedness and citation precision both
  rest on a judge whose agreement with a human has not yet been measured on the
  30-item sample. Until that is done they are a judge's opinion, not a
  measurement.
- **39 of 167 citations went unjudged** in test 5 — the judge returned no
  verdict for them. They are excluded from the rate rather than assumed either
  way, so that figure covers 128 citations, not all of them.
- **Token prices are hard-coded constants** in `eval/run_eval.py`. The
  cost-per-query figure is only as current as those rates.
- **Front matter is not indexed** — page-one colour legends and Section A's
  preamble. Several labelling approaches produced worse citations than omission,
  so it is excluded rather than cited wrongly.
- **Structured F1 data is deliberately absent.** Vector retrieval cannot count or
  aggregate; "how many races did X win" belongs in a database, not an embedding
  index. Putting results data behind a vector index is a common mistake this
  project avoids on purpose.
- **No semantic reranker.** It requires a paid Search tier, and Azure AI Search
  cannot change tier after creation.
- **Index storage is at 44.8 MB of the 50 MB free-tier cap**, which constrains
  further experiments such as a chunk-size sweep.

## Stack

Python 3.13 · Azure OpenAI (`text-embedding-3-small`, `gpt-4.1-mini`) ·
Azure AI Search (HNSW vectors + BM25) · Azure Blob Storage · PyMuPDF · tiktoken ·
NumPy

Corpus: FIA 2026 Formula 1 Regulations, Sections A–F. The PDFs are FIA copyright
and are not redistributed here; `scripts/download_regs.py` fetches them from
fia.com and records a manifest so the corpus version is reproducible.
