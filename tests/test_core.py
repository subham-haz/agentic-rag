"""
Unit Tests for Deterministic Components
==========================================

These tests verify the pure-logic components of the system that DON'T require
any external services (no database, no OpenAI API, no Langfuse).

This is an important design principle: by separating pure logic (fusion.py,
safe_math.py) from I/O-heavy code (vector_store.py, graph.py), we can test
the core algorithms quickly and reliably without any setup.

What's tested:
    1. Min-max normalization: Core building block of score fusion
    2. Hybrid fusion: Merging vector + BM25 results with deduplication
    3. Safe math evaluator: Arithmetic evaluation + security (no code injection)

Run these tests with:
    pytest tests/ -v
"""

from app.agents.safe_math import evaluate_expression
from app.core.schemas import RetrievedChunk
from app.rag.fusion import fuse, minmax


def test_minmax_normalization():
    """
    Test min-max normalization produces correct [0, 1] range scaling.

    Verifies three cases:
        - Normal case: [1, 3, 5] -> [0.0, 0.5, 1.0] (lowest=0, highest=1, middle=0.5)
        - Zero-range: [2, 2] -> [0.0, 0.0] (all same value, avoid division by zero)
        - Empty input: [] -> [] (no values to normalize)
    """
    assert minmax([1.0, 3.0, 5.0]) == [0.0, 0.5, 1.0]
    assert minmax([2.0, 2.0]) == [0.0, 0.0]  # zero-range guard
    assert minmax([]) == []


def test_hybrid_fusion_blends_and_dedupes():
    """
    Test that hybrid fusion correctly merges and deduplicates results from
    two different retrieval methods (vector + BM25).

    Scenario:
        - Vector search found documents "a" and "b"
        - BM25 search found documents "b" and "c"
        - Document "b" appears in BOTH → should be deduplicated (union = {a, b, c})
        - All hybrid scores should be in [0, 1] after normalization
        - Results should be sorted by hybrid score (descending)
    """
    # Simulated vector search results
    vector_hits = [
        RetrievedChunk(document_id="a", content="x", vector_score=0.9),
        RetrievedChunk(document_id="b", content="y", vector_score=0.1),
    ]

    # Simulated BM25 search results (note: "b" appears in both)
    bm25_hits = [
        RetrievedChunk(document_id="b", content="y", bm25_score=10.0),
        RetrievedChunk(document_id="c", content="z", bm25_score=1.0),
    ]

    # Fuse with equal weights (alpha=0.5 -> 50% vector, 50% BM25)
    fused = fuse(vector_hits, bm25_hits, alpha=0.5)

    # Verify deduplication: "b" should appear only once in the union
    ids = {c.document_id for c in fused}
    assert ids == {"a", "b", "c"}  # All three unique docs present

    # Verify all hybrid scores are normalized to [0, 1]
    assert all(0.0 <= c.hybrid_score <= 1.0 for c in fused)

    # Verify results are sorted by hybrid score (highest first)
    assert fused == sorted(fused, key=lambda c: c.hybrid_score, reverse=True)


def test_calculator_safe_eval():
    """
    Test the safe arithmetic evaluator for correctness AND security.

    Correctness tests:
        - "12.5 * (3 + 4)" should equal "87.5" (basic arithmetic)
        - "2 ** 10" should equal "1024.0" (exponentiation)

    Security test:
        - "__import__('os')" should return an Error message, NOT execute code
        - This verifies the AST-based evaluator blocks code injection attacks
    """
    # Test basic arithmetic with parentheses
    assert evaluate_expression("12.5 * (3 + 4)") == "87.5"

    # Test exponentiation
    assert evaluate_expression("2 ** 10") == "1024.0"

    # SECURITY: Attempting to import modules should fail safely
    # If this somehow executed, it would be a critical vulnerability
    assert "Error" in evaluate_expression("__import__('os')")
