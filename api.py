
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_engine import answer_question


app = FastAPI(
    title="PyDocsIQ API",
    description="Hybrid RAG-based Python Documentation Assistant",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="Ask a question about Python documentation"
    )


@app.get("/")
def home():
    return {
        "message": "Welcome to PyDocsIQ API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        result = answer_question(question)

        return {
            "question": question,
            "answer": result["answer"],
            "citations": result["citations"]
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process question: {str(error)}"
        )
