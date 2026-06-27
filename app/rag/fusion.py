"""
Score Fusion Logic for Hybrid Retrieval
========================================

This module implements the score fusion step of the hybrid retrieval pipeline.
It takes results from two different retrieval methods (dense vector + sparse BM25)
and combines them into a single, unified ranking.

Why fusion is needed:
    - Vector search scores are cosine similarities (0 to 1)
    - BM25 scores are TF-IDF based (0 to ~infinity)
    - These scales are NOT comparable, so we can't just add them directly

Solution: Min-Max Normalization + Weighted Blending
    1. Normalize each score list to [0, 1] range using min-max scaling
    2. Blend them with a configurable alpha weight:
       hybrid_score = alpha * vector_score + (1 - alpha) * bm25_score

    alpha=0.5 gives equal weight to both methods (recommended default).
    alpha=0.7 would favor semantic (vector) matches.
    alpha=0.3 would favor keyword (BM25) matches.

This module is kept dependency-free (pure Python + our schemas) so it can be
unit tested without any database or model dependencies.
"""

from __future__ import annotations

from app.core.schemas import RetrievedChunk


def minmax(values: list[float]) -> list[float]:
    """
    Normalize a list of values to the [0, 1] range using min-max scaling.

    Formula: normalized = (value - min) / (max - min)

    Edge cases:
        - Empty list -> returns empty list
        - All values identical -> returns all 0.0 (avoids division by zero)

    Args:
        values: List of raw scores to normalize.

    Returns:
        list[float]: Normalized scores where the lowest becomes 0.0 and the highest becomes 1.0.

    Examples:
        minmax([1.0, 3.0, 5.0]) -> [0.0, 0.5, 1.0]
        minmax([2.0, 2.0])      -> [0.0, 0.0]   (zero range, all become 0)
        minmax([])               -> []
    """
    if not values:
        return []

    lo, hi = min(values), max(values)

    # Guard against division by zero when all values are the same
    if hi - lo < 1e-9:
        return [0.0 for _ in values]

    return [(v - lo) / (hi - lo) for v in values]


def fuse(
    vector_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    alpha: float,
) -> list[RetrievedChunk]:
    """
    Fuse vector (dense) and BM25 (sparse) retrieval results into one unified ranking.

    Algorithm:
        1. Normalize vector scores to [0, 1] using min-max scaling
        2. Normalize BM25 scores to [0, 1] using min-max scaling
        3. Merge results into a single pool (deduplicating by document_id)
        4. Compute hybrid_score = alpha * vector_score + (1 - alpha) * bm25_score
        5. Sort by hybrid_score descending (best first)

    Deduplication: If a document appears in BOTH result sets, its scores from
    both methods are combined. If it appears in only one, the missing score
    defaults to 0.0.

    Args:
        vector_hits: Results from dense (embedding) retrieval with vector_score populated.
        bm25_hits:   Results from sparse (BM25) retrieval with bm25_score populated.
        alpha:       Weight for vector scores (0.0 to 1.0).
                     Higher alpha = more weight on semantic similarity.
                     Lower alpha = more weight on keyword matching.

    Returns:
        list[RetrievedChunk]: Deduplicated, fused results sorted by hybrid_score (descending).
    """
    # Pool for deduplication: maps document_id -> RetrievedChunk
    pool: dict[str, RetrievedChunk] = {}

    # Step 1: Normalize vector scores and add to pool
    for hit, norm in zip(vector_hits, minmax([h.vector_score for h in vector_hits])):
        hit.vector_score = norm  # Replace raw score with normalized score
        pool[hit.document_id] = hit

    # Step 2: Normalize BM25 scores and merge into pool
    for hit, norm in zip(bm25_hits, minmax([h.bm25_score for h in bm25_hits])):
        if hit.document_id in pool:
            # Document already in pool from vector search -> add BM25 score to it
            pool[hit.document_id].bm25_score = norm
        else:
            # New document only found by BM25 -> add to pool
            hit.bm25_score = norm
            pool[hit.document_id] = hit

    # Step 3: Compute blended hybrid score for every document in the pool
    for chunk in pool.values():
        chunk.hybrid_score = alpha * chunk.vector_score + (1 - alpha) * chunk.bm25_score

    # Step 4: Sort by hybrid score (highest first) and return
    return sorted(pool.values(), key=lambda c: c.hybrid_score, reverse=True)
