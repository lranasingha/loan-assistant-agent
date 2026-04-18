"""
Business Loan Assistant — FastAPI Application.

This is the main entry point for the backend API. It exposes:
  GET  /health  → simple liveness check
  POST /chat    → send a question, get an AI-generated answer

📚 HOW THE API IS STRUCTURED (Coaching Note):
─────────────────────────────────────────────────────────────────────
FastAPI uses Pydantic models to define the shape of request and response
bodies. This gives us three things for free:
  1. Automatic validation — FastAPI rejects malformed requests before they
     reach our code (e.g. missing fields, wrong types).
  2. Auto-generated docs — visit /docs to get a live Swagger UI.
  3. Type safety — Python knows exactly what fields exist on the model.

Notice how we import `get_rag_chain` at the module level. This means our
tests can patch it with `@patch("app.main.get_rag_chain")` to inject a
fake chain without touching real Ollama or Chroma.
─────────────────────────────────────────────────────────────────────
"""

import logging
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.agent.chain import get_rag_chain  # imported at module level — enables mocking

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Business Loan Assistant API",
    description="AI-powered assistant for business loan credit applicants.",
    version="1.0.0",
)


# ─────────────────────────────────────────────────────────
# Pydantic models — request and response shapes
# ─────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Incoming chat request from the frontend."""
    question: str = Field(
        ...,
        min_length=1,
        description="The question from the credit applicant.",
        examples=["What documents do I need to apply for a business loan?"],
    )


class SourceDocument(BaseModel):
    """A single source document chunk returned alongside the answer."""
    source_file: str
    source_type: str
    chunk_index: int


class ChatResponse(BaseModel):
    """Outgoing chat response returned to the frontend."""
    answer: str
    sources: list[SourceDocument]


# ─────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────

@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> Any:
    """
    Accept a question from a credit applicant and return an AI-generated answer.

    The answer is grounded in the ingested knowledge base (loan products,
    FAQs, policies). Source documents are returned alongside the answer
    so the user can verify where the information came from.

    Returns HTTP 503 if the AI service (Ollama) is unavailable.
    """
    try:
        chain = get_rag_chain()
        result = chain.invoke({"input": request.question})

        # Extract source metadata from retrieved context documents
        sources: list[SourceDocument] = []
        for doc in result.get("context", []):
            meta = doc.metadata
            sources.append(
                SourceDocument(
                    source_file=meta.get("source_file", "unknown"),
                    source_type=meta.get("source_type", "unknown"),
                    chunk_index=meta.get("chunk_index", -1),
                )
            )

        return ChatResponse(
            answer=result["answer"],
            sources=sources,
        )

    except Exception as exc:
        logger.error("RAG chain error: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=503,
            content={"detail": "AI service temporarily unavailable. Please try again shortly."},
        )
