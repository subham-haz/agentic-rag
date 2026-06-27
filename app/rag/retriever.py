"""
Hybrid Retriever — The Complete Retrieval Pipeline
====================================================

This module orchestrates the FULL retrieval pipeline that the agent uses to find
relevant document chunks. It combines multiple retrieval strategies for maximum
recall and precision:

    Pipeline stages:
    ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
    │  Dense   │   │  Sparse  │   │  Score   │   │ Cross-   │
    │ (vector) │ + │  (BM25)  │ → │  Fusion  │ → │ Encoder  │ → Final Results
    │  Search  │   │  Search  │   │          │   │ Rerank   │
    └──────────┘   └──────────┘   └──────────┘   └──────────┘

    1. Dense Search:  Embed query → find similar vectors in pgvector (semantic matching)
    2. Sparse Search: Tokenize query → score documents with BM25 (keyword matching)
    3. Score Fusion:  Min-max normalize both score lists → blend with alpha weight
    4. Cross-Encoder Rerank: A more accurate (but slower) model re-scores the top
       candidates to push the truly relevant ones to the top

Why this architecture?
    - Dense retrieval catches semantic matches ("automobile" → "car")
    - Sparse retrieval catches exact keyword matches ("pgvector" → "pgvector")
    - Fusion combines the best of both worlds
    - Reranking adds a final precision boost using a cross-encoder model

The entire pipeline is wrapped in a Langfuse trace span for observability,
recording how many results came from each stage.
"""

from __future__ import annotations

from app.core.config import get_settings
from app.core.logging_config import get_logger
from app.core.schemas import RetrievedChunk
from app.observability.langfuse_client import trace_span
from app.rag.bm25_index import bm25_search
from app.rag.fusion import fuse as _fuse
from app.rag.fusion import minmax as _minmax
from app.rag.vector_store import vector_search

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Cross-Encoder Reranker Setup
# ---------------------------------------------------------------------------
# The cross-encoder is a more accurate but slower model that looks at the
# (query, document) PAIR together, rather than encoding them separately.
# This makes it better at judging relevance but too slow to run on all documents,
# so we only rerank the top candidates from the fusion step.
#
# If sentence-transformers is not installed, reranking is skipped gracefully.
# ---------------------------------------------------------------------------

try:
    from sentence_transformers import CrossEncoder

    # Lazy-loaded singleton for the reranker model
    _RERANKER: CrossEncoder | None = None

    def _get_reranker() -> CrossEncoder | None:
        """
        Lazy-load the cross-encoder reranker model (singleton).

        Uses "cross-encoder/ms-marco-MiniLM-L-6-v2", a lightweight model trained
        on the MS MARCO passage ranking dataset. It's small enough for CPU inference
        but accurate enough for production reranking.

        Returns:
            CrossEncoder: The loaded reranker model, or None if loading fails.
        """
        global _RERANKER
        if _RERANKER is None:
            _RERANKER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return _RERANKER

except ImportError:  # pragma: no cover
    # sentence-transformers not installed -> reranking is disabled
    def _get_reranker():  # type: ignore
        """Return None when sentence-transformers is not installed (reranking disabled)."""
        return None


def _rerank(query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
    """
    Rerank candidate chunks using a cross-encoder model for higher precision.

    The cross-encoder takes (query, document_text) pairs and produces a relevance
    score. Unlike bi-encoders (used in vector search), cross-encoders see both
    texts simultaneously, allowing much more accurate relevance judgments.

    If the reranker is not available, falls back to simply truncating the list.

    Args:
        query:  The user's search query.
        chunks: Candidate chunks from the fusion step (already roughly ranked).
        top_n:  How many top results to keep after reranking.

    Returns:
        list[RetrievedChunk]: The top_n most relevant chunks after reranking.
    """
    reranker = _get_reranker()

    # Fallback: if no reranker available, just take the first top_n from fusion
    if reranker is None or not chunks:
        return chunks[:top_n]

    # Create (query, document) pairs for the cross-encoder
    pairs = [(query, c.content) for c in chunks]

    # Get relevance scores from the cross-encoder (one score per pair)
    scores = reranker.predict(pairs)

    # Attach rerank scores to chunks for transparency and debugging
    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = float(score)

    # Sort by rerank score (highest first) and return top_n
    ranked = sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)
    return ranked[:top_n]


def hybrid_retrieve(query: str) -> list[RetrievedChunk]:
    """
    Execute the full hybrid retrieval pipeline: dense + sparse + fusion + rerank.

    This is the main entry point called by the agent's knowledge_base_search tool.
    It runs the complete pipeline and returns the most relevant document chunks.

    The entire operation is wrapped in a Langfuse trace span for observability,
    recording metrics like:
        - Number of vector (dense) hits
        - Number of BM25 (sparse) hits
        - Number of candidates after fusion
        - Document IDs of the final returned results

    Args:
        query: The user's natural language question.

    Returns:
        list[RetrievedChunk]: The top reranked chunks, ready to be used as context
                              for the LLM to generate an answer.
    """
    settings = get_settings()

    # Wrap the entire retrieval in a Langfuse trace span for observability
    with trace_span(
        "hybrid_retrieve",
        input={"query": query},
        metadata={"top_k": settings.retrieval_top_k, "alpha": settings.hybrid_alpha},
    ) as span:

        # Stage 1: Dense (vector/semantic) search using pgvector
        vector_hits = vector_search(query, settings.retrieval_top_k)

        # Stage 2: Sparse (keyword/BM25) search
        bm25_hits = bm25_search(query, settings.retrieval_top_k)

        # Stage 3: Fuse results with weighted score blending
        fused = _fuse(vector_hits, bm25_hits, settings.hybrid_alpha)

        # Stage 4: Rerank the fused candidates with cross-encoder for final precision
        reranked = _rerank(query, fused, settings.rerank_top_n)

        # Record retrieval metrics on the Langfuse span for debugging
        if span is not None:
            span.update(
                output={
                    "n_vector": len(vector_hits),
                    "n_bm25": len(bm25_hits),
                    "n_fused": len(fused),
                    "returned": [c.document_id for c in reranked],
                }
            )

        logger.info(
            "Retrieved v=%d b=%d fused=%d -> %d",
            len(vector_hits), len(bm25_hits), len(fused), len(reranked),
        )

        return reranked
