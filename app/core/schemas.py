"""
Shared Pydantic Schemas (Data Models)
======================================

This module defines ALL the data structures used across the application.
Using Pydantic models ensures:
    - Automatic validation (e.g., a query can't be empty)
    - Type safety (catch bugs early)
    - Auto-generated API docs (FastAPI uses these to create Swagger UI)
    - Easy serialization to/from JSON

These models flow through the system like this:

    ChatRequest (user input)
        -> Document / RetrievedChunk (retrieval layer)
        -> ChatResponse (final output with answer + citations)

    EvalSample -> EvalResult (evaluation pipeline)
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    """
    Represents a single chunk of a document stored in the knowledge base.

    When raw documents are ingested, they are split into smaller chunks.
    Each chunk becomes a Document with a unique ID, the text content,
    and metadata about where it came from.

    Attributes:
        id:       A unique identifier (UUID) for this chunk.
        content:  The actual text content of the chunk.
        metadata: Extra info like source filename, chunk index, etc.
    """
    id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """
    A document chunk that was retrieved during a search, along with its relevance scores.

    When the retrieval pipeline runs, it scores each chunk using multiple methods:
        - vector_score:  Cosine similarity from dense (embedding) search (0 to 1)
        - bm25_score:    BM25 keyword matching score (0 to ~inf, then normalized)
        - hybrid_score:  Weighted blend of vector + BM25 scores after normalization
        - rerank_score:  Score from the cross-encoder reranker (most accurate but slowest)

    Attributes:
        document_id:  The unique ID of the source document chunk.
        content:      The text content of the retrieved chunk.
        metadata:     Additional metadata (source file, chunk index, etc.).
        vector_score: Dense retrieval similarity score (higher = more semantically similar).
        bm25_score:   Sparse retrieval keyword match score (higher = more keyword overlap).
        hybrid_score: Combined score after fusion of vector and BM25.
        rerank_score: Optional cross-encoder reranking score for final precision.
    """
    document_id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_score: float = 0.0
    bm25_score: float = 0.0
    hybrid_score: float = 0.0
    rerank_score: float | None = None


class ChatRequest(BaseModel):
    """
    The incoming request from a user asking a question.

    This is what the POST /chat endpoint expects as JSON input.

    Example JSON:
        {
            "query": "What retrieval strategy does this system use?",
            "session_id": "demo-session-1",
            "user_id": "user-42",
            "stream": false
        }

    Attributes:
        query:      The user's question (must not be empty).
        session_id: Optional ID to group multiple messages into a conversation.
                    Also used for Langfuse session tracking.
        user_id:    Optional user identifier for Langfuse user tracking.
        stream:     Whether to stream the response token-by-token (future feature).
    """
    query: str = Field(..., min_length=1, description="User question")
    session_id: str | None = Field(
        default=None, description="Conversation/session identifier for tracing"
    )
    user_id: str | None = Field(default=None)
    stream: bool = False


class Citation(BaseModel):
    """
    A reference to a source document that supports part of the answer.

    Citations are extracted from tool outputs where the agent referenced
    specific documents using [doc:<id>] markers.

    Attributes:
        document_id: The unique ID of the cited document chunk.
        snippet:     A short preview of the cited document's content.
        metadata:    Additional metadata about the source document.
    """
    document_id: str
    snippet: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """
    The response returned to the user after the agent processes their question.

    Contains the AI-generated answer along with supporting citations,
    which tools were used, and observability metadata.

    Example JSON response:
        {
            "answer": "The system uses hybrid retrieval combining...",
            "citations": [{"document_id": "abc-123", "snippet": "..."}],
            "tools_used": ["knowledge_base_search"],
            "trace_id": "trace-xyz",
            "latency_ms": 1234.56
        }

    Attributes:
        answer:     The AI-generated answer text.
        citations:  List of source documents that support the answer.
        tools_used: Names of tools the agent called (e.g., "knowledge_base_search", "calculator").
        trace_id:   Langfuse trace ID for debugging/observability (None if Langfuse is disabled).
        latency_ms: How long the entire request took in milliseconds.
    """
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    trace_id: str | None = None
    latency_ms: float | None = None


class EvalSample(BaseModel):
    """
    A single test case for evaluating the RAG system's quality.

    Each sample contains a question, the expected answer (ground truth),
    the contexts that were retrieved, and the answer the system actually generated.

    Attributes:
        question:     The test question to ask the system.
        ground_truth: The expected correct answer (used for recall metrics).
                      Can be None if we only want to measure faithfulness/relevancy.
        contexts:     The text content of retrieved document chunks.
        answer:       The system's generated answer (filled in during evaluation).
    """
    question: str
    ground_truth: str | None = None
    contexts: list[str] = Field(default_factory=list)
    answer: str | None = None


class EvalResult(BaseModel):
    """
    The result of running one evaluation metric on one sample.

    Attributes:
        metric: Name of the metric (e.g., "faithfulness", "answer_relevancy").
        score:  The metric score from 0.0 (worst) to 1.0 (best).
        detail: Additional info like the judge's reasoning for the score.
    """
    metric: str
    score: float
    detail: dict[str, Any] = Field(default_factory=dict)


# Type alias for the agent's routing decision.
# The agent can decide to: retrieve documents, calculate, search the web, or respond directly.
AgentDecision = Literal["retrieve", "calculate", "web_search", "respond"]
