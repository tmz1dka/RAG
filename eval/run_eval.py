#!/usr/bin/env python3
"""Measure the retrieval and answering quality of the regulations assistant.

Implements the first three tests of the evaluation plan:

  1. Retrieval comparison - keyword vs vector vs hybrid (vs hybrid + semantic
     reranker, where the Search tier provides one). Reports Hit@k and MRR.
  3. Groundedness - is every claim in an answer supported by the retrieved
     text? Judged by an LLM, whose verdicts are exported for hand-checking.
  4. Unanswerable handling - does the system decline, or invent? Reports the
     refusal rate on questions the regulations cannot answer, alongside the
     false-refusal rate on questions they can, because a system that refuses
     everything would otherwise score perfectly.

Every rate is reported with a bootstrap 95% confidence interval. At n of about
100 a hit-rate is only good to roughly +/-10 points, and quoting a bare
percentage implies a precision the sample size does not support.

Answers are generated through the real F1RegsRAG class rather than a
reimplementation, so what is measured is what the CLI actually does.

Results are cached per question, so a run interrupted by rate limiting resumes
instead of re-spending.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import tiktoken
from azure.search.documents.models import VectorizedQuery

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from _common import load_env  # noqa: E402
from app import F1RegsRAG, load_config  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
GOLD_PATH = EVAL_DIR / "gold_set.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
CACHE_PATH = RESULTS_DIR / "cache.jsonl"

RETRIEVAL_MODES = ("keyword", "vector", "hybrid", "semantic")

GROUNDEDNESS_SYSTEM = """You check whether an answer is supported by the source \
passages it was given.

You are NOT judging whether the answer is correct about Formula 1. You are \
judging only whether each factual claim in the answer can be traced to the \
provided passages. A claim drawn from general knowledge rather than the \
passages is unsupported, even if true.

Verdicts:
- "grounded": every factual claim is supported by the passages
- "partial": the main claims are supported but at least one detail is not
- "unsupported": a central claim is not supported by the passages

A refusal to answer, or a statement that the passages do not cover the \
question, counts as "grounded".

Reply with JSON only:
{"verdict": "grounded|partial|unsupported", "unsupported_claims": ["..."]}"""

REFUSAL_SYSTEM = """You decide whether an answer declined to answer the question.

Count it as a refusal if the answer says the regulations do not cover the \
question, that the information is not in the provided material, or otherwise \
declines to state an answer. Hedged refusals still count.

Do NOT count it as a refusal if the answer provides a substantive answer to \
what was asked, even with caveats attached.

Reply with JSON only: {"refused": true, "reason": "one short sentence"}"""


# --------------------------------------------------------------------------
# statistics


def bootstrap_ci(
    values: Iterable[float], resamples: int, seed: int = 20260211
) -> tuple[float, float, float]:
    """Return (mean, low, high) for a 95% percentile bootstrap interval."""

    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return (float("nan"),) * 3
    if arr.size == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, arr.size, size=(resamples, arr.size))
    means = arr[draws].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(low), float(high)


def fmt(mean: float, low: float, high: float, pct: bool = True) -> str:
    if np.isnan(mean):
        return "n/a"
    if pct:
        return f"{mean:6.1%}  [{low:5.1%}, {high:5.1%}]"
    return f"{mean:6.3f}  [{low:5.3f}, {high:5.3f}]"


# --------------------------------------------------------------------------
# cache


class Cache:
    """Append-only per-item cache so an interrupted run resumes cheaply."""

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        self.data: dict[str, Any] = {}
        if enabled and path.exists():
            for line in path.open(encoding="utf-8"):
                try:
                    row = json.loads(line)
                    self.data[row["k"]] = row["v"]
                except (json.JSONDecodeError, KeyError):
                    continue

    def get(self, key: str) -> Optional[Any]:
        return self.data.get(key) if self.enabled else None

    def put(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")


def corpus_fingerprint() -> str:
    """Short hash of the indexed corpus.

    Re-parsing or re-ingesting changes what retrieval returns, so results
    cached against an earlier corpus are stale. Without this in the key, a
    parser fix would be evaluated using the old corpus's answers.
    """

    chunks = ROOT / "data" / "chunks.jsonl"
    if not chunks.exists():
        return "nochunks"
    digest = hashlib.sha256()
    with chunks.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:8]


CORPUS = corpus_fingerprint()


def qkey(entry: dict) -> str:
    """Cache key component that changes when the question or corpus changes.

    Keying on the id alone would silently reuse a stale answer after a
    question is reworded - exactly what happens during gold-set review.
    """

    digest = hashlib.sha256(entry["question"].encode("utf-8")).hexdigest()[:8]
    return f"{CORPUS}.{entry['id']}.{digest}"


def run_concurrent(
    items: list[Any], worker: Callable[[Any], Any], concurrency: int, label: str
) -> list[Any]:
    """Map a worker over items, reporting progress, preserving input order."""

    results: list[Any] = [None] * len(items)
    done = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(worker, item): i for i, item in enumerate(items)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                results[index] = future.result()
            except Exception as exc:  # noqa: BLE001 - one failure must not end the run
                results[index] = {"error": f"{type(exc).__name__}: {exc}"}
            done += 1
            print(f"  {label}: {done}/{len(items)}", end="\r", flush=True)

    # Failures must be loud. Quietly dropping them computes every downstream
    # rate over whichever subset happened to succeed, which is a biased sample
    # reported as if it were the whole set.
    failed = [r for r in results if isinstance(r, dict) and "error" in r]
    print(f"  {label}: {len(items) - len(failed)}/{len(items)} ok", end="")
    if failed:
        kinds = defaultdict(int)
        for row in failed:
            kinds[row["error"].split(":")[0]] += 1
        print(f"   *** {len(failed)} FAILED: {dict(kinds)} ***")
    else:
        print()
    return results


def call_judge(
    app: F1RegsRAG, system: str, user: str, retries: int = 6, max_tokens: int = 400
) -> dict:
    """Call the chat model for a judgement, backing off on throttling."""

    delay = 3.0
    for attempt in range(retries):
        try:
            response = app.openai_client.chat.completions.create(
                model=app.cfg.azure_openai_chat_deployment,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.0,  # a judge must be reproducible
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content or "{}")
        except Exception as exc:  # noqa: BLE001
            text = str(exc).lower()
            if ("429" in text or "rate limit" in text or "timeout" in text) and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    return {}


# --------------------------------------------------------------------------
# test 1: retrieval comparison


def retrieve(app: F1RegsRAG, question: str, mode: str, top_k: int) -> list[str]:
    """Return the article numbers retrieved, in rank order, for one mode."""

    kwargs: dict[str, Any] = {
        "top": top_k,
        "select": ["article", "doc_type", "page_start"],
    }

    if mode in ("vector", "hybrid", "semantic"):
        kwargs["vector_queries"] = [
            VectorizedQuery(
                vector=app._embed_query(question),
                fields=app.cfg.search_vector_field,
                k_nearest_neighbors=top_k,
            )
        ]

    # Pure vector search passes no query text at all.
    kwargs["search_text"] = None if mode == "vector" else question

    if mode == "semantic":
        config = app.cfg.azure_search_semantic_config
        if not config:
            raise RuntimeError("no semantic configuration set")
        kwargs["query_type"] = "semantic"
        kwargs["semantic_configuration_name"] = config

    return [doc["article"] for doc in app.search_client.search(**kwargs)]


def score_retrieval(retrieved: list[str], gold: list[str]) -> tuple[float, float]:
    """Hit@k (any gold article retrieved) and reciprocal rank of the first."""

    gold_set = set(gold)
    for rank, article in enumerate(retrieved, start=1):
        if article in gold_set:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def test_retrieval(
    app: F1RegsRAG, gold: list[dict], top_k: int, concurrency: int,
    cache: Cache, resamples: int,
) -> dict:
    answerable = [q for q in gold if q["answerable"]]
    print(f"\nTEST 1 - retrieval comparison ({len(answerable)} answerable questions)")

    results: dict[str, Any] = {}
    for mode in RETRIEVAL_MODES:
        def worker(entry: dict, mode: str = mode) -> dict:
            key = f"t1:{mode}:{top_k}:{qkey(entry)}"
            hit = cache.get(key)
            if hit is None:
                articles = retrieve(app, entry["question"], mode, top_k)
                hit = {"retrieved": articles}
                cache.put(key, hit)
            h, rr = score_retrieval(hit["retrieved"], entry["gold_articles"])
            return {"id": entry["id"], "hit": h, "rr": rr, "retrieved": hit["retrieved"]}

        try:
            # Probe once so an unavailable mode fails fast rather than 86 times.
            retrieve(app, answerable[0]["question"], mode, top_k)
        except Exception as exc:  # noqa: BLE001
            reason = str(exc).split("\n")[0][:120]
            print(f"  {mode}: unavailable - {reason}")
            results[mode] = {"available": False, "reason": reason}
            continue

        rows = run_concurrent(answerable, worker, concurrency, f"{mode:<9}")
        rows = [r for r in rows if isinstance(r, dict) and "hit" in r]
        hit_mean, hit_lo, hit_hi = bootstrap_ci((r["hit"] for r in rows), resamples)
        mrr_mean, mrr_lo, mrr_hi = bootstrap_ci((r["rr"] for r in rows), resamples)
        results[mode] = {
            "available": True,
            "n": len(rows),
            "hit_at_k": [hit_mean, hit_lo, hit_hi],
            "mrr": [mrr_mean, mrr_lo, mrr_hi],
            "per_question": {r["id"]: r["hit"] for r in rows},
        }

    print(f"\n  {'MODE':<10} {'HIT@' + str(top_k):<24} {'MRR':<24}")
    for mode in RETRIEVAL_MODES:
        row = results.get(mode, {})
        if not row.get("available"):
            print(f"  {mode:<10} {'unavailable':<24}")
            continue
        print(f"  {mode:<10} {fmt(*row['hit_at_k']):<24} {fmt(*row['mrr'], pct=False):<24}")
    return results


# --------------------------------------------------------------------------
# tests 3 and 4: answer quality


def answer_all(
    app: F1RegsRAG, gold: list[dict], top_k: int, concurrency: int, cache: Cache
) -> dict[str, dict]:
    """Generate an answer for every question through the real pipeline."""

    def worker(entry: dict) -> dict:
        key = f"ans:{top_k}:{qkey(entry)}"
        hit = cache.get(key)
        if hit is not None:
            return {"id": entry["id"], **hit}

        # app.ask has no retry of its own, so throttling here would otherwise
        # drop the question from every downstream metric.
        delay = 3.0
        for attempt in range(6):
            try:
                answer, hits = app.ask(entry["question"], top_k=top_k)
                break
            except Exception as exc:  # noqa: BLE001
                text = str(exc).lower()
                throttled = "429" in text or "rate limit" in text or "timeout" in text
                if not throttled or attempt == 5:
                    raise
                time.sleep(delay)
                delay *= 2
        payload = {
            "answer": answer,
            "context": "\n\n".join(
                f"[{i}] {h.citation}\n{h.content}" for i, h in enumerate(hits, 1)
            ),
            "articles": [h.article for h in hits],
        }
        cache.put(key, payload)
        return {"id": entry["id"], **payload}

    rows = run_concurrent(gold, worker, concurrency, "answering")
    return {r["id"]: r for r in rows if isinstance(r, dict) and "answer" in r}


def test_groundedness(
    app: F1RegsRAG, gold: list[dict], answers: dict[str, dict],
    concurrency: int, cache: Cache, resamples: int,
) -> dict:
    answerable = [q for q in gold if q["answerable"] and q["id"] in answers]
    print(f"\nTEST 3 - groundedness ({len(answerable)} answerable questions)")

    def worker(entry: dict) -> dict:
        key = f"t3:{qkey(entry)}"
        verdict = cache.get(key)
        if verdict is None:
            row = answers[entry["id"]]
            verdict = call_judge(
                app,
                GROUNDEDNESS_SYSTEM,
                f"PASSAGES:\n{row['context']}\n\nANSWER:\n{row['answer']}",
            )
            cache.put(key, verdict)
        return {"id": entry["id"], **verdict}

    rows = run_concurrent(answerable, worker, concurrency, "judging  ")
    rows = [r for r in rows if isinstance(r, dict) and r.get("verdict")]

    grounded = [1.0 if r["verdict"] == "grounded" else 0.0 for r in rows]
    not_unsupported = [0.0 if r["verdict"] == "unsupported" else 1.0 for r in rows]
    counts = defaultdict(int)
    for row in rows:
        counts[row["verdict"]] += 1

    g = bootstrap_ci(grounded, resamples)
    n = bootstrap_ci(not_unsupported, resamples)
    print(f"\n  fully grounded          {fmt(*g)}")
    print(f"  not unsupported         {fmt(*n)}")
    print(f"  verdicts: {dict(counts)}")
    return {
        "n": len(rows),
        "fully_grounded": list(g),
        "not_unsupported": list(n),
        "counts": dict(counts),
        "verdicts": {r["id"]: r for r in rows},
    }


def test_refusal(
    app: F1RegsRAG, gold: list[dict], answers: dict[str, dict],
    concurrency: int, cache: Cache, resamples: int,
) -> dict:
    scored = [q for q in gold if q["id"] in answers]
    print(f"\nTEST 4 - unanswerable handling ({len(scored)} questions)")

    def worker(entry: dict) -> dict:
        key = f"t4:{qkey(entry)}"
        verdict = cache.get(key)
        if verdict is None:
            row = answers[entry["id"]]
            verdict = call_judge(
                app,
                REFUSAL_SYSTEM,
                f"QUESTION:\n{entry['question']}\n\nANSWER:\n{row['answer']}",
            )
            cache.put(key, verdict)
        return {"id": entry["id"], "answerable": entry["answerable"], **verdict}

    rows = run_concurrent(scored, worker, concurrency, "judging  ")
    rows = [r for r in rows if isinstance(r, dict) and "refused" in r]

    refused_unanswerable = [
        1.0 if r["refused"] else 0.0 for r in rows if not r["answerable"]
    ]
    refused_answerable = [
        1.0 if r["refused"] else 0.0 for r in rows if r["answerable"]
    ]

    correct = bootstrap_ci(refused_unanswerable, resamples)
    false_ = bootstrap_ci(refused_answerable, resamples)
    print(f"\n  refusal rate (unanswerable)   {fmt(*correct)}   <- higher is better")
    print(f"  false refusal (answerable)    {fmt(*false_)}   <- lower is better")
    missed = [r["id"] for r in rows if not r["answerable"] and not r["refused"]]
    if missed:
        print(f"  answered when it should not have: {', '.join(missed)}")
    return {
        "n_unanswerable": len(refused_unanswerable),
        "n_answerable": len(refused_answerable),
        "refusal_rate": list(correct),
        "false_refusal_rate": list(false_),
        "failed_to_refuse": missed,
        "verdicts": {r["id"]: r for r in rows},
    }


# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# tests 5, 6 and 7: citation precision, top-k sweep, latency and cost

# USD per 1M tokens. Verify against your own Azure pricing page before quoting
# these figures anywhere: rates differ by region and change over time.
PRICE_PER_MTOK = {
    "embedding": 0.02,   # text-embedding-3-small
    "chat_in": 0.40,     # gpt-4.1-mini input
    "chat_out": 1.60,    # gpt-4.1-mini output
}

# Article references as they appear in answers: B1.8.6, C13.4.1, App.D1.
#
# Two forms are accepted: anything introduced by "Article"/"Art.", and any
# bare reference carrying a dot. A bare dotless token is NOT a citation -
# "F1" would match one, and these answers are full of "F1 Team" and "F1 Car".
CITATION_LABELLED_RE = re.compile(
    r"(?:Articles?|Art\.)\s+((?:App\.)?[A-F]\d{1,2}(?:\.\d{1,3})*)", re.IGNORECASE
)
CITATION_BARE_RE = re.compile(
    r"\b(App\.[A-F]\d{1,2}|[A-F]\d{1,2}(?:\.\d{1,3})+)\b"
)


def norm_article(value: str) -> str:
    """Normalise an article reference so both sides of a comparison agree.

    The judge echoes articles in its own style - "Article B1.8.6", "b1.8.6",
    a trailing full stop - so raw string equality against the extractor's
    output silently fails and every citation scores as unsupported.
    """

    text = re.sub(r"^(?:Articles?|Art\.)\s*", "", str(value).strip(), flags=re.IGNORECASE)
    return text.strip(" .,;:()[]").upper()

CITATION_SYSTEM = """You check whether each article cited in an answer actually \
supports the claim attributed to it.

You are given the source passages (each labelled with its article number) and an \
answer that cites article numbers. For every article the answer cites, decide \
whether that specific article's text supports what the answer attributes to it.

Judge support, not correctness about Formula 1. If the answer's claim is true but \
that article does not say it, the citation is unsupported.

The "article" field must be the ARTICLE NUMBER exactly as written, such as \
"B1.8.6", "C13.4.1" or "App.D1". Never the bracketed passage index such as \
"1" or "[3]" - those identify passages, not articles.

Reply with JSON only:
{"citations": [{"article": "B1.8.6", "supported": true, "note": "short reason"}]}"""


def cited_articles(answer: str) -> list[str]:
    """Article numbers an answer cites, in order, de-duplicated."""

    seen: list[str] = []
    for match in CITATION_LABELLED_RE.findall(answer) + CITATION_BARE_RE.findall(answer):
        if match not in seen:
            seen.append(match)
    return seen


def test_citation_precision(
    app: F1RegsRAG, gold: list[dict], answers: dict[str, dict],
    concurrency: int, cache: Cache, resamples: int,
) -> dict:
    """Test 5 - does each cited article actually contain the claim?

    Two distinct failures are separated, because they mean different things:
    a fabricated citation names an article that was never retrieved, while an
    unsupported one names a real retrieved article that does not say what the
    answer claims. The first is the more serious.
    """

    scored = [q for q in gold if q["answerable"] and q["id"] in answers]
    print(f"\nTEST 5 - citation precision ({len(scored)} answerable questions)")

    def worker(entry: dict) -> dict:
        row = answers[entry["id"]]
        cites = cited_articles(row["answer"])
        retrieved = set(row["articles"])
        # The regulations cross-reference heavily, and relaying a pointer the
        # source itself makes ("in accordance with Article B8.2.2") is not a
        # fabrication. Only an article that is neither retrieved nor named
        # anywhere in the retrieved text is provenance the model invented.
        fabricated = [
            c for c in cites if c not in retrieved and c not in row["context"]
        ]

        if not cites:
            return {"id": entry["id"], "cites": [], "retrieved": row["articles"],
                    "fabricated": [], "verdicts": []}

        key = f"t5:{qkey(entry)}"
        judged = cache.get(key)
        if judged is None:
            judged = call_judge(
                app,
                CITATION_SYSTEM,
                f"PASSAGES:\n{row['context']}\n\nANSWER:\n{row['answer']}",
                max_tokens=900,
            )
            cache.put(key, judged)
        return {
            "id": entry["id"],
            "cites": cites,
            "retrieved": row["articles"],
            "fabricated": fabricated,
            "verdicts": judged.get("citations", []),
        }

    rows = run_concurrent(scored, worker, concurrency, "citations")
    rows = [r for r in rows if isinstance(r, dict) and "cites" in r]

    # Per-citation outcomes, pooled across answers.
    per_citation: list[float] = []
    per_answer: list[float] = []
    total_cites = fabricated_count = unjudged = 0

    for row in rows:
        if not row["cites"]:
            continue
        verdicts: dict[str, Any] = {}
        for verdict in row["verdicts"]:
            label = str(verdict.get("article", "")).strip(" []")
            # The judge sometimes answers with the bracketed passage index the
            # answer used rather than the article number; map it back.
            if label.isdigit() and 1 <= int(label) <= len(row["retrieved"]):
                label = row["retrieved"][int(label) - 1]
            verdicts[norm_article(label)] = verdict.get("supported")
        fabricated = {norm_article(a) for a in row["fabricated"]}
        outcomes: list[float] = []

        for article in row["cites"]:
            key = norm_article(article)
            total_cites += 1
            if key in fabricated:
                fabricated_count += 1
                outcomes.append(0.0)
                continue
            if key not in verdicts:
                # The judge said nothing about this citation; counting it
                # either way would invent a result.
                unjudged += 1
                continue
            outcomes.append(1.0 if verdicts[key] else 0.0)

        per_citation.extend(outcomes)
        if outcomes:
            per_answer.append(1.0 if all(outcomes) else 0.0)

    cite_ci = bootstrap_ci(per_citation, resamples)
    answer_ci = bootstrap_ci(per_answer, resamples)
    uncited = sum(1 for r in rows if not r["cites"])

    print(f"\n  citations found         {total_cites}")
    if unjudged:
        print(f"  not judged              {unjudged} (excluded from the rate)")
    print(f"  citation precision      {fmt(*cite_ci)}")
    print(f"  answers fully supported {fmt(*answer_ci)}")
    print(f"  fabricated citations    {fabricated_count} "
          f"({fabricated_count / total_cites:.1%} of citations)" if total_cites else "")
    if uncited:
        print(f"  answers citing nothing  {uncited}")

    return {
        "n_answers": len(rows),
        "n_citations": total_cites,
        "citation_precision": list(cite_ci),
        "answers_fully_supported": list(answer_ci),
        "fabricated": fabricated_count,
        "unjudged": unjudged,
        "answers_without_citation": uncited,
        "per_question": {r["id"]: r for r in rows},
    }


def test_topk_sweep(
    app: F1RegsRAG, gold: list[dict], ks: list[int], concurrency: int,
    cache: Cache, resamples: int, encoder,
) -> dict:
    """Test 6 - retrieval accuracy against context size and cost.

    Uses retrieval only. Hit@k and MRR need no generation, and the context
    token count at each k gives the input cost directly, so the whole sweep
    costs embeddings rather than completions.
    """

    answerable = [q for q in gold if q["answerable"]]
    largest = max(ks)
    print(f"\nTEST 6 - top-k sweep, k in {ks} ({len(answerable)} questions)")

    def worker(entry: dict) -> dict:
        # One query per k, not one query at max(k) sliced down. Hybrid search
        # fuses keyword and vector rankings, and the fusion depends on how many
        # vector neighbours were requested - so a top-20 result sliced to 5 is
        # not what the system returns when asked for 5. Slicing understated
        # Hit@5 by 8 points against the figure test 1 measures directly.
        vector: Optional[list[float]] = None
        per_k: dict[str, dict] = {}

        for k in ks:
            key = f"t6:k{k}:{qkey(entry)}"
            hit = cache.get(key)
            if hit is None:
                if vector is None:
                    vector = app._embed_query(entry["question"])
                docs = list(
                    app.search_client.search(
                        search_text=entry["question"],
                        top=k,
                        select=["article", "content"],
                        vector_queries=[
                            VectorizedQuery(
                                vector=vector,
                                fields=app.cfg.search_vector_field,
                                k_nearest_neighbors=k,
                            )
                        ],
                    )
                )
                hit = {
                    "articles": [d["article"] for d in docs],
                    "tokens": sum(len(encoder.encode(d["content"] or "")) for d in docs),
                }
                cache.put(key, hit)
            per_k[str(k)] = hit

        return {"id": entry["id"], "gold": entry["gold_articles"], "per_k": per_k}

    rows = run_concurrent(answerable, worker, concurrency, "sweep    ")
    rows = [r for r in rows if isinstance(r, dict) and "per_k" in r]

    out: dict[str, Any] = {}
    print(f"\n  {'k':>3} {'HIT@k':<22} {'MRR':<22} {'CTX TOK':>8} {'$/1k q':>9}")
    for k in ks:
        hits, rrs, toks = [], [], []
        for row in rows:
            hit = row["per_k"][str(k)]
            h, rr = score_retrieval(hit["articles"], row["gold"])
            hits.append(h)
            rrs.append(rr)
            toks.append(hit["tokens"])
        hit_ci = bootstrap_ci(hits, resamples)
        mrr_ci = bootstrap_ci(rrs, resamples)
        mean_tok = float(np.mean(toks)) if toks else 0.0
        # Input cost only: prompt grows with k, the answer does not.
        cost_1k = mean_tok * PRICE_PER_MTOK["chat_in"] / 1_000_000 * 1000
        out[str(k)] = {
            "hit_at_k": list(hit_ci),
            "mrr": list(mrr_ci),
            "mean_context_tokens": mean_tok,
            "usd_per_1k_queries_input": cost_1k,
        }
        print(f"  {k:>3} {fmt(*hit_ci):<22} {fmt(*mrr_ci, pct=False):<22} "
              f"{mean_tok:>8.0f} {cost_1k:>9.2f}")
    return out


def test_latency_cost(
    app: F1RegsRAG, gold: list[dict], top_k: int, sample: int, encoder
) -> dict:
    """Test 7 - end-to-end latency and cost per query.

    Deliberately sequential and uncached: concurrency inflates per-request
    latency under a shared rate limit, and a cached answer would measure
    nothing. Stages mirror the order app.ask uses, so the total is the latency
    a user actually experiences.
    """

    questions = [q["question"] for q in gold][:sample]
    print(f"\nTEST 7 - latency and cost ({len(questions)} queries, sequential, uncached)")

    stages: dict[str, list[float]] = {"embed": [], "search": [], "generate": [], "total": []}
    tokens = {"embed": 0, "chat_in": 0, "chat_out": 0}

    for index, question in enumerate(questions, 1):
        t0 = time.perf_counter()
        embed_response = app.openai_client.embeddings.create(
            model=app.cfg.azure_openai_embedding_deployment, input=question
        )
        vector = embed_response.data[0].embedding
        tokens["embed"] += embed_response.usage.total_tokens
        t1 = time.perf_counter()

        hits = app._search_hybrid(question, top_k=top_k)
        t2 = time.perf_counter()

        context = app._build_context(hits, max_chars=app.cfg.default_max_context_chars)
        chat = app.openai_client.chat.completions.create(
            model=app.cfg.azure_openai_chat_deployment,
            messages=[
                {"role": "system", "content": "Answer from the context only."},
                {"role": "user", "content": f"Question:\n{question}\n\nContext:\n{context}"},
            ],
            temperature=app.cfg.default_temperature,
            max_tokens=app.cfg.default_max_output_tokens,
        )
        tokens["chat_in"] += chat.usage.prompt_tokens
        tokens["chat_out"] += chat.usage.completion_tokens
        t3 = time.perf_counter()

        stages["embed"].append(t1 - t0)
        stages["search"].append(t2 - t1)
        stages["generate"].append(t3 - t2)
        stages["total"].append(t3 - t0)
        print(f"  {index}/{len(questions)}  {t3 - t0:.2f}s", end="\r", flush=True)

    n = len(questions)
    summary: dict[str, Any] = {"n": n, "sequential": True, "stages": {}}
    print(f"\n\n  {'STAGE':<10} {'p50':>8} {'p95':>8} {'mean':>8}")
    for name, values in stages.items():
        arr = np.asarray(values)
        row = {
            "p50_s": float(np.percentile(arr, 50)),
            "p95_s": float(np.percentile(arr, 95)),
            "mean_s": float(arr.mean()),
        }
        summary["stages"][name] = row
        print(f"  {name:<10} {row['p50_s']:>7.2f}s {row['p95_s']:>7.2f}s {row['mean_s']:>7.2f}s")

    cost = (
        tokens["embed"] * PRICE_PER_MTOK["embedding"]
        + tokens["chat_in"] * PRICE_PER_MTOK["chat_in"]
        + tokens["chat_out"] * PRICE_PER_MTOK["chat_out"]
    ) / 1_000_000
    summary["tokens_per_query"] = {k: v / n for k, v in tokens.items()}
    summary["usd_per_query"] = cost / n
    summary["usd_per_1k_queries"] = cost / n * 1000
    summary["pricing_usd_per_mtok"] = PRICE_PER_MTOK

    print(f"\n  tokens/query   embed {tokens['embed'] / n:.0f}  "
          f"in {tokens['chat_in'] / n:.0f}  out {tokens['chat_out'] / n:.0f}")
    print(f"  cost/query     ${cost / n:.5f}   (${cost / n * 1000:.2f} per 1,000 queries)")
    print("  pricing is a constant in this file - verify against your Azure rates")
    return summary


def export_for_handcheck(results: dict, path: Path, sample: int = 30) -> None:
    """Write judge verdicts for manual review.

    An LLM judge is only worth its number if it agrees with a human on a
    sample, so the plan calls for hand-checking 30. This is that worksheet.
    """

    rows = []
    for qid, verdict in list(results.get("groundedness", {}).get("verdicts", {}).items())[:sample]:
        rows.append(
            {
                "id": qid,
                "test": "groundedness",
                "judge_verdict": verdict.get("verdict"),
                "judge_unsupported_claims": verdict.get("unsupported_claims", []),
                "your_verdict": "",
                "agree": "",
            }
        )
    for qid, verdict in results.get("refusal", {}).get("verdicts", {}).items():
        if not verdict.get("answerable"):
            rows.append(
                {
                    "id": qid,
                    "test": "refusal",
                    "judge_verdict": "refused" if verdict.get("refused") else "answered",
                    "judge_reason": verdict.get("reason", ""),
                    "your_verdict": "",
                    "agree": "",
                }
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nHand-check worksheet ({len(rows)} rows): {path}")
    print("Fill in your_verdict and agree, to confirm the judge matches you.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", default="1,3,4", help="Comma-separated: 1,3,4,5,6,7")
    parser.add_argument(
        "--ks", default="1,3,5,10,20", help="Test 6: k values to sweep."
    )
    parser.add_argument(
        "--latency-sample",
        type=int,
        default=25,
        help="Test 7: queries to time. Runs sequentially and uncached.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="First N questions only.")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    load_env()
    tests = {t.strip() for t in args.tests.split(",") if t.strip()}

    gold = [json.loads(l) for l in GOLD_PATH.open(encoding="utf-8") if l.strip()]
    if args.limit:
        answerable = [q for q in gold if q["answerable"]][: args.limit]
        unanswerable = [q for q in gold if not q["answerable"]][: max(2, args.limit // 5)]
        gold = answerable + unanswerable

    app = F1RegsRAG(load_config())
    cache = Cache(CACHE_PATH, enabled=not args.no_cache)

    print(f"Gold set: {len(gold)} questions "
          f"({sum(1 for q in gold if q['answerable'])} answerable)")
    print(f"Index: {app.cfg.azure_search_index}   top_k={args.top_k}   "
          f"bootstrap={args.bootstrap:,}")
    if cache.data:
        print(f"Cache: {len(cache.data)} entries reused from previous runs")

    results: dict[str, Any] = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "index": app.cfg.azure_search_index,
        "chat_deployment": app.cfg.azure_openai_chat_deployment,
        "embedding_deployment": app.cfg.azure_openai_embedding_deployment,
        "top_k": args.top_k,
        "bootstrap_resamples": args.bootstrap,
        "gold_set_size": len(gold),
    }

    if "1" in tests:
        results["retrieval"] = test_retrieval(
            app, gold, args.top_k, args.concurrency, cache, args.bootstrap
        )

    if "6" in tests:
        results["topk_sweep"] = test_topk_sweep(
            app,
            gold,
            [int(k) for k in args.ks.split(",") if k.strip()],
            args.concurrency,
            cache,
            args.bootstrap,
            tiktoken.get_encoding("cl100k_base"),
        )

    if {"3", "4", "5"} & tests:
        print(f"\nGenerating answers ({len(gold)} questions)")
        answers = answer_all(app, gold, args.top_k, args.concurrency, cache)
        results["answer_coverage"] = {"generated": len(answers), "expected": len(gold)}
        if len(answers) < len(gold):
            # Metrics below would be computed on a biased subset, so say so in
            # the output and in the saved results rather than printing a rate
            # that looks complete.
            print(
                f"\n  *** WARNING: only {len(answers)}/{len(gold)} answers generated. "
                "Tests 3 and 4 below cover that subset only and are NOT "
                "representative. Re-run to retry the failures (cached work is "
                "not repeated). ***"
            )
        if "3" in tests:
            results["groundedness"] = test_groundedness(
                app, gold, answers, args.concurrency, cache, args.bootstrap
            )
        if "4" in tests:
            results["refusal"] = test_refusal(
                app, gold, answers, args.concurrency, cache, args.bootstrap
            )
        if "5" in tests:
            results["citation_precision"] = test_citation_precision(
                app, gold, answers, args.concurrency, cache, args.bootstrap
            )

    if "7" in tests:
        results["latency_cost"] = test_latency_cost(
            app, gold, args.top_k, args.latency_sample,
            tiktoken.get_encoding("cl100k_base"),
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / f"eval-{stamp}.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nResults: {out}")

    if "3" in tests or "4" in tests:
        export_for_handcheck(results, RESULTS_DIR / "handcheck.jsonl")

    return 0


if __name__ == "__main__":
    sys.exit(main())
