import json
import logging
import os
import time
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi


logger = logging.getLogger(__name__)


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

PYTHON_VERSION = "3.14.0"

EMBEDDINGS_PATH = (
    BASE_DIR / "processed" / f"embeddings-{PYTHON_VERSION}.json"
)

FAISS_INDEX_PATH = (
    BASE_DIR / "processed" / f"faiss-{PYTHON_VERSION}.index"
)

TOP_K = 5
RRF_K = 60
RERANK_CANDIDATES = 10
MIN_RELEVANCE_SCORE = 3

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

MAX_RETRIES = 2
RETRY_BASE_SECONDS = 1.0
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class ServiceNotReadyError(RuntimeError):
    """Raised when required configuration or index artifacts are unavailable."""


# =====================================================
# 2. HELPERS
# =====================================================

def _load_env():
    load_dotenv(BASE_DIR / ".env", override=False)


def check_readiness() -> dict:
    """Check whether required env vars and index files exist without exposing secrets or paths."""
    _load_env()

    checks = {
        "api_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "embeddings_file": EMBEDDINGS_PATH.is_file(),
        "faiss_index_file": FAISS_INDEX_PATH.is_file(),
    }

    return {
        "ready": all(checks.values()),
        "python_version": PYTHON_VERSION,
        "checks": checks,
    }


def _call_with_retry(func, *args, **kwargs):
    """Retry transient Gemini API failures with short exponential backoff."""
    last_error = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            return func(*args, **kwargs)
        except Exception as error:
            last_error = error
            status_code = getattr(error, "code", None)

            is_retryable = (
                status_code in RETRYABLE_STATUS_CODES
                or isinstance(error, (TimeoutError, ConnectionError))
            )

            if not is_retryable or attempt >= MAX_RETRIES:
                raise

            delay = RETRY_BASE_SECONDS * (2 ** attempt)
            logger.warning(
                "Transient Gemini error (code=%s), retrying in %.1fs (%d/%d).",
                status_code,
                delay,
                attempt + 1,
                MAX_RETRIES,
            )
            time.sleep(delay)

    raise last_error


# =====================================================
# 3. LOAD RESOURCES ONCE
# =====================================================

@lru_cache(maxsize=1)
def load_resources():
    _load_env()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        logger.error("GEMINI_API_KEY is not configured.")
        raise ServiceNotReadyError("GEMINI_API_KEY is not configured.")

    if not EMBEDDINGS_PATH.is_file():
        logger.error("Embeddings file not found: %s", EMBEDDINGS_PATH)
        raise ServiceNotReadyError("Embeddings file is missing.")

    if not FAISS_INDEX_PATH.is_file():
        logger.error("FAISS index file not found: %s", FAISS_INDEX_PATH)
        raise ServiceNotReadyError("FAISS index file is missing.")

    client = genai.Client(api_key=api_key)

    with open(EMBEDDINGS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not data:
        raise ServiceNotReadyError("Embeddings file is empty.")

    index = faiss.read_index(str(FAISS_INDEX_PATH))

    if index.ntotal != len(data):
        logger.error(
            "FAISS index count (%d) does not match embeddings count (%d).",
            index.ntotal,
            len(data),
        )
        raise ServiceNotReadyError(
            "FAISS index count does not match embeddings count."
        )

    documents = [item.get("text", "") for item in data]

    tokenized_documents = [
        document.lower().split()
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    return client, data, index, bm25


def _rerank_candidates(client, query: str, candidate_chunks: list, data: list) -> list:
    """Rerank RRF candidates using Gemini, falling back to RRF order on errors."""
    rerank_candidates = []

    for idx, _rrf_score in candidate_chunks:
        chunk = data[idx]
        rerank_candidates.append({
            "index": idx,
            "section": chunk.get("section", "Unknown"),
            "source": chunk.get("source", "Unknown"),
            "text": chunk.get("text", ""),
        })

    rerank_prompt = f"""
You are a retrieval relevance evaluator.

Evaluate how relevant each documentation chunk is
to answering the user's question.

User question:
{query}

Retrieved chunks:
{json.dumps(rerank_candidates, ensure_ascii=False)}

Return ONLY valid JSON in this format:

{{
  "results": [
    {{
      "index": 0,
      "relevance_score": 5,
      "reason": "Short explanation"
    }}
  ]
}}

Scoring:
5 = Directly answers the question.
4 = Highly relevant supporting information.
3 = Partially relevant.
2 = Weakly relevant.
1 = Mostly irrelevant.
0 = Completely irrelevant.

Do not reward chunks merely because they contain
some words from the question.

Include every candidate index exactly once.
"""

    try:
        rerank_response = _call_with_retry(
            client.models.generate_content,
            model=GENERATION_MODEL,
            contents=rerank_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )

        raw_text = (rerank_response.text or "").strip()
        if not raw_text:
            raise ValueError("Empty rerank response from Gemini.")

        rerank_data = json.loads(raw_text)
        results = rerank_data.get("results")
        if not isinstance(results, list):
            raise ValueError("Rerank response missing 'results' list.")

        score_map = {}
        for item in results:
            if not isinstance(item, dict):
                continue
            if "index" in item and "relevance_score" in item:
                try:
                    score_map[int(item["index"])] = int(item["relevance_score"])
                except (TypeError, ValueError):
                    continue

        if not score_map:
            raise ValueError("Rerank response contained no valid scores.")

        reranked_results = []
        for idx, rrf_score in candidate_chunks:
            relevance = score_map.get(idx, 0)
            if relevance >= MIN_RELEVANCE_SCORE:
                reranked_results.append((idx, rrf_score, relevance))

        reranked_results.sort(
            key=lambda item: (item[2], item[1]),
            reverse=True,
        )

        return reranked_results

    except Exception:
        logger.warning(
            "Gemini reranking failed; falling back to RRF ranking.",
            exc_info=True,
        )
        return [
            (idx, rrf_score, None)
            for idx, rrf_score in candidate_chunks
        ]


# =====================================================
# 4. MAIN RAG FUNCTION
# =====================================================

def answer_question(query: str):
    query = query.strip()

    if not query:
        raise ValueError("Question cannot be empty.")

    client, data, index, bm25 = load_resources()

    # -------------------------------------------------
    # QUERY EMBEDDING
    # -------------------------------------------------

    query_response = _call_with_retry(
        client.models.embed_content,
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        ),
    )

    if not query_response.embeddings or not query_response.embeddings[0].values:
        raise RuntimeError("Embedding model returned empty vector.")

    query_vector = np.array(
        query_response.embeddings[0].values,
        dtype="float32",
    ).reshape(1, -1)

    if query_vector.shape[1] != index.d:
        raise RuntimeError(
            f"Embedding dimension mismatch: query={query_vector.shape[1]}, index={index.d}."
        )

    # -------------------------------------------------
    # FAISS SEMANTIC SEARCH
    # -------------------------------------------------

    _distances, indices = index.search(
        query_vector,
        min(TOP_K, len(data)),
    )

    faiss_results = [
        int(idx)
        for idx in indices[0]
        if idx >= 0
    ]

    # -------------------------------------------------
    # BM25 KEYWORD SEARCH
    # -------------------------------------------------

    bm25_scores = bm25.get_scores(query.lower().split())

    bm25_indices = np.argsort(bm25_scores)[::-1][:TOP_K]

    bm25_results = [
        int(idx)
        for idx in bm25_indices
        if bm25_scores[idx] > 0
    ]

    # -------------------------------------------------
    # RECIPROCAL RANK FUSION
    # -------------------------------------------------

    rrf_scores = {}

    for rank, idx in enumerate(faiss_results, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

    for rank, idx in enumerate(bm25_results, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)

    final_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    # -------------------------------------------------
    # GEMINI RERANKING (WITH RRF FALLBACK)
    # -------------------------------------------------

    candidate_chunks = final_results[:RERANK_CANDIDATES]

    if not candidate_chunks:
        return {
            "answer": (
                "I could not find sufficient evidence in "
                "the retrieved Python documentation to "
                "answer this question."
            ),
            "citations": [],
        }

    reranked_results = _rerank_candidates(
        client, query, candidate_chunks, data
    )

    # -------------------------------------------------
    # CONTEXT AND CITATIONS
    # -------------------------------------------------

    top_chunks = reranked_results[:TOP_K]

    if not top_chunks:
        return {
            "answer": (
                "I could not find sufficient evidence in "
                "the retrieved Python documentation to "
                "answer this question."
            ),
            "citations": [],
        }

    context_parts = []
    citations = []

    for rank, (idx, _rrf_score, relevance) in enumerate(top_chunks, start=1):
        chunk = data[idx]

        citation_id = f"S{rank}"

        source = chunk.get("source", "Unknown source")
        section = chunk.get("section", "Unknown section")
        version = chunk.get("version", PYTHON_VERSION)

        citations.append({
            "citation_id": citation_id,
            "source": source,
            "section": section,
            "version": version,
            "relevance_score": relevance,
        })

        context_parts.append(
            f"""
[{citation_id}]
Source: {source}
Section: {section}
Python Version: {version}

Documentation:
{chunk.get("text", "")}
"""
        )

    context = "\n".join(context_parts)

    # -------------------------------------------------
    # GEMINI ANSWER GENERATION
    # -------------------------------------------------

    answer_prompt = f"""
You are PyDocsIQ, a Python documentation assistant.

Answer the user's question using ONLY the documentation
provided in the context below.

User Question:
{query}

Documentation Context:
{context}

Instructions:
1. Use only information supported by the documentation.
2. Do not invent facts or unsupported examples.
3. Explain concepts in simple and clear language.
4. Include Python code examples only when supported
   by the documentation.
5. Add citations like [S1], [S2] next to claims.
6. If the context does not contain sufficient evidence,
   clearly say so.
7. Never fabricate citations.

Generate a helpful answer.
"""

    answer_response = _call_with_retry(
        client.models.generate_content,
        model=GENERATION_MODEL,
        contents=answer_prompt,
    )

    answer = (answer_response.text or "").strip()
    if not answer:
        raise RuntimeError("Generation model returned an empty answer.")

    return {
        "answer": answer,
        "citations": citations,
    }
