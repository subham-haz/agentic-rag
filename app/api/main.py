"""
FastAPI Application — REST API for the Agentic RAG Service
=============================================================

This module exposes the Agentic RAG system as a web service with three endpoints:

    POST /chat      — Send a question, get an AI-generated answer with citations
    POST /feedback  — Attach user feedback (thumbs up/down) to a Langfuse trace
    GET  /health    — Health check returning system status

The application uses FastAPI's lifespan context manager to:
    - Configure logging at startup
    - Flush Langfuse events at shutdown (ensures no data is lost)

How to run:
    uvicorn app.api.main:app --reload

    Then visit http://localhost:8000/docs for interactive API documentation (Swagger UI).

Example curl request:
    curl -X POST http://localhost:8000/chat \\
      -H "Content-Type: application/json" \\
      -d '{"query": "What retrieval strategy does this system use?", "session_id": "demo"}'
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.agents.graph import run_agent
from app.core.config import get_settings
from app.core.logging_config import configure_logging, get_logger
from app.core.schemas import ChatRequest, ChatResponse
from app.observability.langfuse_client import flush, get_langfuse, score_trace

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager — runs code at startup and shutdown.

    Startup:
        - Configures structured logging across the application
        - Logs the current environment (dev/staging/prod)

    Shutdown:
        - Flushes any pending Langfuse events to ensure no data is lost
        - Logs a shutdown confirmation

    This replaces the deprecated @app.on_event("startup") / @app.on_event("shutdown")
    pattern with the modern async context manager approach.
    """
    # --- Startup code (runs when the server starts) ---
    configure_logging()
    logger.info("Starting Agentic RAG service (env=%s).", get_settings().environment)

    yield  # The application runs between yield and the code below

    # --- Shutdown code (runs when the server stops) ---
    flush()  # Ensure all Langfuse events are sent before exit
    logger.info("Shutdown complete; flushed Langfuse.")


# ---------------------------------------------------------------------------
# FastAPI Application Instance
# ---------------------------------------------------------------------------
# This is the main FastAPI app object. The `lifespan` parameter tells FastAPI
# to run our startup/shutdown code. The metadata (title, description, version)
# appears in the auto-generated API documentation at /docs.
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Agentic RAG Service",
    description="Production-grade RAG + Agents with Langfuse observability.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """
    Health check endpoint.

    Returns the current status of the service, including:
        - status: Always "ok" if the server is running
        - environment: Current deployment environment (dev/staging/prod)
        - langfuse: Whether Langfuse tracing is active (True/False)

    This endpoint is typically used by:
        - Load balancers to check if the service is healthy
        - Monitoring systems to verify uptime
        - Docker/Kubernetes health checks

    Returns:
        dict: Health status information.
    """
    return {
        "status": "ok",
        "environment": get_settings().environment,
        "langfuse": get_langfuse() is not None,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """
    Main chat endpoint — processes a user question and returns an AI-generated answer.

    This endpoint:
        1. Receives a ChatRequest with the user's question
        2. Passes it to the LangGraph agent (which may call tools like knowledge_base_search)
        3. Returns a ChatResponse with the answer, citations, tools used, and trace ID

    The agent autonomously decides which tools to call based on the question.
    All processing is traced to Langfuse for observability.

    Args:
        request: The incoming chat request (see ChatRequest schema for fields).

    Returns:
        ChatResponse: The structured response with answer, citations, and metadata.

    Raises:
        HTTPException(500): If the agent encounters an unexpected error.
    """
    try:
        return run_agent(
            request.query,
            session_id=request.session_id,
            user_id=request.user_id,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("chat failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


class FeedbackRequest(BaseModel):
    """
    Schema for user feedback on a previous chat response.

    After receiving an answer, users can submit feedback (thumbs up/down)
    which gets attached to the Langfuse trace for quality tracking.

    Attributes:
        trace_id: The Langfuse trace ID from the original ChatResponse.
        score:    Numeric feedback (1.0 = thumbs up, 0.0 = thumbs down).
        comment:  Optional text comment explaining the feedback.
    """
    trace_id: str
    score: float  # 1.0 = thumbs up, 0.0 = thumbs down
    comment: str | None = None


@app.post("/feedback")
def feedback(request: FeedbackRequest) -> dict:
    """
    Feedback endpoint — attach end-user feedback to a Langfuse trace.

    This "closes the eval loop" by connecting production user feedback
    to the actual agent execution trace. In the Langfuse dashboard,
    you can then see which responses users liked/disliked and correlate
    this with retrieval quality and other metrics.

    Args:
        request: The feedback request containing trace_id, score, and optional comment.

    Returns:
        dict: Confirmation that the feedback was recorded.
    """
    # Attach the feedback score to the Langfuse trace
    score_trace(request.trace_id, "user_feedback", request.score, request.comment)

    # Flush immediately to ensure feedback is persisted
    flush()

    return {"status": "recorded"}
