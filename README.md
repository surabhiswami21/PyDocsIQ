# PyDocsIQ – Hybrid RAG-Based Python Documentation Assistant

PyDocsIQ is an AI-powered Python documentation assistant that uses a Hybrid Retrieval-Augmented Generation (RAG) pipeline to answer Python-related questions using official Python documentation.

Instead of relying only on an LLM's internal knowledge, PyDocsIQ retrieves relevant documentation chunks and uses them as context for generating answers.

## Features

- **Semantic Search:** Uses FAISS for vector-based document retrieval.
- **Keyword Search:** Uses BM25 for keyword-based retrieval.
- **Hybrid Retrieval:** Combines search results using Reciprocal Rank Fusion (RRF).
- **LLM-based Reranking:** Uses Gemini to evaluate relevance, with automatic fallback to RRF ranking on transient errors.
- **AI Answer Generation:** Generates documentation-grounded answers using Gemini.
- **Source Citations:** Includes source files, documentation sections, Python version, and relevance score.
- **Production-Ready FastAPI Backend:** Readiness `/health` check, CORS support, input validation, rate limiting, and safe error handling.
- **Evidence-based Responses:** Instructs the LLM to avoid unsupported answers when documentation evidence is insufficient.

## Tech Stack

- Python 3.14
- Google Gemini API (`google-genai`)
- FAISS (`faiss-cpu`)
- BM25 (`rank-bm25`)
- NumPy
- FastAPI & Uvicorn
- Pydantic
- Python-dotenv

## Architecture

1. Fetch official Python documentation (`fetch_docs.py`).
2. Parse and split documentation into structured chunks (`chunk_docs.py`).
3. Generate embeddings using Gemini (`generate_embeddings.py`).
4. Build and save the FAISS vector index (`build_faiss.py`).
5. Combine FAISS + BM25 results using Reciprocal Rank Fusion (`rag_engine.py`).
6. Rerank retrieved chunks using Gemini (with RRF fallback).
7. Generate cited answers and expose them through FastAPI (`api.py`).

## Project Structure

```text
PyDocsIQ/
│
├── docs/
│   └── python-3.14.0/
│
├── processed/
│   ├── embeddings-3.14.0.json   # Required runtime artifact (tracked)
│   └── faiss-3.14.0.index       # Required runtime artifact (tracked)
│
├── .env.example
├── .gitignore
├── .dockerignore
├── .python-version
├── Dockerfile
├── Procfile
├── render.yaml
├── requirements.txt
├── fetch_docs.py
├── chunk_docs.py
├── generate_embeddings.py
├── build_faiss.py
├── rag_engine.py
└── api.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/surabhiswami21/PyDocsIQ.git
cd PyDocsIQ
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Copy `.env.example` to `.env` and fill in your key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
CORS_ORIGINS=*
RATE_LIMIT_PER_MINUTE=20
MAX_QUESTION_LENGTH=1000
PORT=8000
```

Never commit your `.env` file or expose your API key.

## Rebuilding the Index (Optional)

Prebuilt `processed/embeddings-3.14.0.json` and `processed/faiss-3.14.0.index` are tracked so deployments work without calling Gemini at build time. To rebuild them:

```bash
python fetch_docs.py
python chunk_docs.py
python generate_embeddings.py
python build_faiss.py
```

## Running Locally

Start the FastAPI server:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## Deployment

### Render
This repository includes `render.yaml` with `healthCheckPath: /health`. Connect the repo in Render, set `GEMINI_API_KEY` (and optionally restrict `CORS_ORIGINS`), and deploy.

### Railway / Procfile Platforms
Uses `Procfile`:

```text
web: uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}
```

Set `GEMINI_API_KEY` in the platform's environment variables.

### Docker

```bash
docker build -t pydocsiq-api .
docker run -p 8000:8000 -e GEMINI_API_KEY=your_key pydocsiq-api
```

## API Usage

### `GET /health`
Returns `200` when `GEMINI_API_KEY`, embeddings, and the FAISS index are all available, or `503` otherwise (without exposing secrets or server paths).

### `POST /ask`

Request:

```json
{
  "question": "What are Python lists?"
}
```

Returns the generated `answer` along with `citations` (`citation_id`, `source`, `section`, `version`, `relevance_score`). `relevance_score` is `null` if reranking fell back to RRF order.

## Current Documentation Scope

- Python documentation version: 3.14.0
- Currently fetched tutorial files: `introduction.rst` and `controlflow.rst` (73 chunks)

## Future Improvements

- Expand documentation coverage.
- Add automated evaluation and unit tests.
- Develop a frontend interface.
- Improve citation verification and answer reliability.
- Move persistent rate limiting to Redis for multi-worker deployments.

## Author

Developed as a Python, Generative AI, and RAG-based learning project.
