# PyDocsIQ – Hybrid RAG-Based Python Documentation Assistant

PyDocsIQ is an AI-powered Python documentation assistant that uses a Hybrid Retrieval-Augmented Generation (RAG) pipeline to answer Python-related questions using official Python documentation.

Instead of relying only on an LLM's internal knowledge, PyDocsIQ retrieves relevant documentation chunks and uses them as context for generating answers.

## Features

- **Semantic Search:** Uses FAISS for vector-based document retrieval.
- **Keyword Search:** Uses BM25 for keyword-based retrieval.
- **Hybrid Retrieval:** Combines search results using Reciprocal Rank Fusion (RRF).
- **LLM-based Reranking:** Uses Gemini to evaluate the relevance of retrieved chunks.
- **AI Answer Generation:** Generates documentation-grounded answers using Gemini.
- **Source Citations:** Includes source files, documentation sections, and Python version.
- **FastAPI Backend:** Exposes the RAG pipeline through a REST API.
- **Evidence-based Responses:** Instructs the LLM to avoid unsupported answers when documentation evidence is insufficient.

## Tech Stack

- Python
- Google Gemini API
- FAISS
- BM25
- NumPy
- FastAPI
- Uvicorn
- Python-dotenv

## Architecture

1. Fetch official Python documentation.
2. Parse and split documentation into structured chunks.
3. Generate embeddings using Gemini.
4. Store and retrieve vectors using FAISS.
5. Perform keyword retrieval using BM25.
6. Combine results using Reciprocal Rank Fusion.
7. Rerank retrieved chunks using Gemini.
8. Generate answers using retrieved documentation context.
9. Return answers and source citations through FastAPI.

## Project Structure

```text
PyDocsIQ/
│
├── docs/
│   └── python-3.14.0/
│
├── processed/
│
├── .env
├── .gitignore
├── requirements.txt
├── fetch_docs.py
├── read_docs.py
├── chunk_docs.py
├── verify_chunks.py
├── generate_embeddings.py
├── build_faiss.py
├── hybrid_search.py
├── rag_engine.py
└── api.py
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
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

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your `.env` file or expose your API key.

## Running the Project

Start the FastAPI server:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## API Usage

**Endpoint:** `POST /ask`

Request:

```json
{
  "question": "What are Python lists?"
}
```

The API returns the generated answer along with source citations.

## Current Documentation Scope

- Python documentation version: 3.14.0
- Currently fetched tutorial files: `introduction.rst` and `controlflow.rst`

## Future Improvements

- Expand documentation coverage.
- Improve retrieval quality and duplicate chunk handling.
- Add automated evaluation and testing.
- Develop a frontend interface.
- Improve citation verification and answer reliability.

## Author

Developed as a Python, Generative AI, and RAG-based learning project.