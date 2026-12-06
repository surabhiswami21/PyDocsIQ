
import json
import os
import numpy as np
import faiss

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi


# =====================================================
# 1. CONFIGURATION
# =====================================================

PYTHON_VERSION = "3.14.0"

EMBEDDINGS_PATH = (
    Path("processed") / f"embeddings-{PYTHON_VERSION}.json"
)

FAISS_INDEX_PATH = (
    Path("processed") / f"faiss-{PYTHON_VERSION}.index"
)

TOP_K = 5
RRF_K = 60

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"


# =====================================================
# 2. LOAD ENVIRONMENT AND GEMINI CLIENT
# =====================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )

client = genai.Client(api_key=api_key)


# =====================================================
# 3. LOAD EMBEDDINGS
# =====================================================

if not EMBEDDINGS_PATH.exists():
    raise FileNotFoundError(
        f"Embeddings file not found: {EMBEDDINGS_PATH}"
    )

with open(EMBEDDINGS_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

if not data:
    raise ValueError("No embeddings found.")

print("\n====================================")
print("       PyDocsIQ - Hybrid RAG")
print("====================================")
print(f"Python Version: {PYTHON_VERSION}")
print(f"Total documents loaded: {len(data)}")


# =====================================================
# 4. LOAD FAISS INDEX
# =====================================================

if not FAISS_INDEX_PATH.exists():
    raise FileNotFoundError(
        f"FAISS index not found: {FAISS_INDEX_PATH}"
    )

index = faiss.read_index(str(FAISS_INDEX_PATH))

if index.ntotal != len(data):
    raise ValueError(
        "FAISS index count does not match embeddings count."
    )

print(f"FAISS vectors loaded: {index.ntotal}")


# =====================================================
# 5. PREPARE BM25
# =====================================================

documents = [
    item["text"] for item in data
]

tokenized_documents = [
    document.lower().split()
    for document in documents
]

bm25 = BM25Okapi(tokenized_documents)


# =====================================================
# 6. GET USER QUERY
# =====================================================

query = input("\nAsk a Python question: ").strip()

if not query:
    raise ValueError("Query cannot be empty.")


# =====================================================
# 7. GENERATE QUERY EMBEDDING
# =====================================================

query_response = client.models.embed_content(
    model=EMBEDDING_MODEL,
    contents=query,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY"
    )
)

query_vector = np.array(
    query_response.embeddings[0].values,
    dtype="float32"
).reshape(1, -1)

if query_vector.shape[1] != index.d:
    raise ValueError(
        f"Embedding dimension mismatch: "
        f"query={query_vector.shape[1]}, index={index.d}"
    )


# =====================================================
# 8. FAISS SEMANTIC SEARCH
# =====================================================

distances, indices = index.search(
    query_vector,
    min(TOP_K, len(data))
)

faiss_results = []

print("\n========== FAISS RESULTS ==========")

for rank, (idx, distance) in enumerate(
    zip(indices[0], distances[0]), start=1
):
    if idx < 0:
        continue

    faiss_results.append(int(idx))

    print(
        f"\nRank: {rank}"
        f"\nSection: {data[idx].get('section', 'Unknown')}"
        f"\nDistance: {distance:.4f}"
    )


# =====================================================
# 9. BM25 KEYWORD SEARCH
# =====================================================

bm25_scores = bm25.get_scores(query.lower().split())

bm25_indices = np.argsort(bm25_scores)[::-1][:TOP_K]

bm25_results = [
    int(idx) for idx in bm25_indices
    if bm25_scores[idx] > 0
]

print("\n========== BM25 RESULTS ==========")

for rank, idx in enumerate(bm25_results, start=1):
    print(
        f"\nRank: {rank}"
        f"\nSection: {data[idx].get('section', 'Unknown')}"
        f"\nBM25 Score: {bm25_scores[idx]:.4f}"
    )


# =====================================================
# 10. RECIPROCAL RANK FUSION (RRF)
# =====================================================

rrf_scores = {}

for rank, idx in enumerate(faiss_results, start=1):
    rrf_scores[idx] = (
        rrf_scores.get(idx, 0) + 1 / (RRF_K + rank)
    )

for rank, idx in enumerate(bm25_results, start=1):
    rrf_scores[idx] = (
        rrf_scores.get(idx, 0) + 1 / (RRF_K + rank)
    )

final_results = sorted(
    rrf_scores.items(),
    key=lambda item: item[1],
    reverse=True
)

print("\n========== HYBRID SEARCH RESULTS ==========")

for rank, (idx, score) in enumerate(
    final_results[:TOP_K], start=1
):
    print(
        f"\nRank: {rank}"
        f"\nSection: {data[idx].get('section', 'Unknown')}"
        f"\nRRF Score: {score:.6f}"
    )


# =====================================================
# 11. GEMINI-BASED RETRIEVAL RERANKING
# =====================================================

candidate_chunks = final_results[:10]

rerank_candidates = []

for idx, rrf_score in candidate_chunks:
    chunk = data[idx]

    rerank_candidates.append({
        "index": idx,
        "section": chunk.get("section", "Unknown"),
        "source": chunk.get("source", "Unknown"),
        "text": chunk.get("text", "")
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
Evaluate actual meaning and evidence.
Include every candidate index exactly once.
"""

rerank_response = client.models.generate_content(
    model=GENERATION_MODEL,
    contents=rerank_prompt,
    config=types.GenerateContentConfig(
        response_mime_type="application/json"
    )
)

rerank_data = json.loads(rerank_response.text)

score_map = {
    item["index"]: item["relevance_score"]
    for item in rerank_data["results"]
}

reranked_results = []

for idx, rrf_score in candidate_chunks:

    relevance = score_map.get(idx, 0)

    if relevance >= 3:
        reranked_results.append(
            (idx, rrf_score, relevance)
        )

reranked_results.sort(
    key=lambda item: (
        item[2],
        item[1]
    ),
    reverse=True
)

print("\n========== RERANKED RESULTS ==========")

for rank, (idx, rrf_score, relevance) in enumerate(
    reranked_results, start=1
):
    print(
        f"\nRank: {rank}"
        f"\nSection: {data[idx].get('section', 'Unknown')}"
        f"\nRelevance: {relevance}/5"
        f"\nRRF Score: {rrf_score:.6f}"
    )


# =====================================================
# 12. PREPARE CONTEXT AND CITATIONS
# =====================================================

top_chunks = reranked_results[:TOP_K]

context_parts = []
citations = []

for rank, (idx, rrf_score, relevance) in enumerate(
    top_chunks, start=1
):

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
        "relevance_score": relevance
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


# =====================================================
# 13. HANDLE NO RELEVANT DOCUMENTATION
# =====================================================

if not top_chunks:

    print("\n========== PyDocsIQ ANSWER ==========")

    print(
        "I could not find sufficient evidence in the "
        "retrieved Python documentation to answer "
        "this question."
    )

    print("\nNo sufficiently relevant documentation found.")

    raise SystemExit(0)

# =====================================================
# 14. GENERATE ANSWER USING GEMINI
# =====================================================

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
4. Include Python code examples only when supported by
   the documentation.
5. Add citations like [S1], [S2] next to the claims
   they support.
6. If the context does not contain sufficient evidence,
   clearly say that you could not find sufficient
   information in the retrieved documentation.
7. Never fabricate citations.

Generate a helpful answer.
"""

answer_response = client.models.generate_content(
    model=GENERATION_MODEL,
    contents=answer_prompt
)

answer = answer_response.text

print("\n========== PyDocsIQ ANSWER ==========\n")
print(answer)


# =====================================================
# 15. DISPLAY SOURCE CITATIONS
# =====================================================

print("\n========== SOURCES / CITATIONS ==========")

if citations:

    for citation in citations:

        print(
            f"\n[{citation['citation_id']}]"
            f"\nSource: {citation['source']}"
            f"\nSection: {citation['section']}"
            f"\nPython Version: {citation['version']}"
            f"\nRelevance Score: "
            f"{citation['relevance_score']}/5"
        )

else:
    print("No citations available.")


# =====================================================
# 16. SEARCH COMPLETED
# =====================================================

print("\nPyDocsIQ search completed successfully!")
