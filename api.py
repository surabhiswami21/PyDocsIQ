import logging
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag_engine import ServiceNotReadyError, answer_question, check_readiness


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        logger.warning("Invalid %s=%r; using default %d.", name, raw, default)
        return default


RATE_LIMIT_PER_MINUTE = _parse_int_env("RATE_LIMIT_PER_MINUTE", 20)
MAX_QUESTION_LENGTH = _parse_int_env("MAX_QUESTION_LENGTH", 1000)

raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
CORS_ORIGINS = [
    origin.strip()
    for origin in raw_origins.split(",")
    if origin.strip()
] or ["*"]

app = FastAPI(
    title="PyDocsIQ API",
    description="Hybrid RAG-based Python Documentation Assistant",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials="*" not in CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


# Simple in-memory per-IP sliding-window rate limiter
_rate_limit_buckets: dict[str, deque[float]] = defaultdict(deque)
_rate_limit_lock = threading.Lock()
RATE_WINDOW_SECONDS = 60.0


def _get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    cutoff = now - RATE_WINDOW_SECONDS

    with _rate_limit_lock:
        bucket = _rate_limit_buckets[client_ip]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= RATE_LIMIT_PER_MINUTE:
            retry_after = max(1, int(RATE_WINDOW_SECONDS - (now - bucket[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

        bucket.append(now)


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="Ask a question about Python documentation",
    )


@app.get("/")
def home():
    return {
        "message": "Welcome to PyDocsIQ API",
        "status": "running",
    }


@app.get("/health")
def health_check():
    readiness = check_readiness()

    if readiness["ready"]:
        return {
            "status": "healthy",
            **readiness,
        }

    return JSONResponse(
        status_code=503,
        content={
            "status": "unhealthy",
            **readiness,
        },
    )


@app.post("/ask")
def ask_question(payload: QuestionRequest, request: Request):
    _enforce_rate_limit(_get_client_ip(request))

    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    try:
        result = answer_question(question)

        return {
            "question": question,
            "answer": result["answer"],
            "citations": result["citations"],
        }

    except HTTPException:
        raise

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid question.",
        )

    except ServiceNotReadyError:
        logger.exception("Service not ready while processing /ask request.")
        raise HTTPException(
            status_code=503,
            detail="Service is not ready. Please check server configuration.",
        )

    except Exception:
        logger.exception("Failed to process /ask request.")
        raise HTTPException(
            status_code=500,
            detail="Internal server error while processing the question. Please try again later.",
        )
