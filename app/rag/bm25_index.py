"""
BM25 Sparse Retrieval Index
=============================

Implements keyword-based (sparse) retrieval using the BM25 (Best Matching 25) algorithm.
This complements the dense/vector retrieval to form a hybrid search system.

What is BM25?
    BM25 is a ranking function used by search engines. It scores documents based on
    how well they match the query KEYWORDS, considering:
        - Term Frequency (TF): How often a query word appears in the document
        - Inverse Document Frequency (IDF): How rare/unique the word is across all documents
        - Document length normalization: Longer documents don't get unfair advantages

Why use BM25 alongside vector search?
    - Vector search excels at SEMANTIC similarity ("car" matches "automobile")
    - BM25 excels at EXACT keyword matching ("pgvector" matches "pgvector")
    - Together (hybrid), they catch both semantic AND keyword matches

    Example where BM25 beats vector search:
        Query: "pgvector configuration"
        BM25 finds docs containing the exact word "pgvector" even if the embedding
        model doesn't understand this technical term well.

Implementation note:
    This is an IN-MEMORY index using rank_bm25. In production, you would use
    PostgreSQL's built-in full-text search (tsvector/tsquery) or Elasticsearch.
    The interface is the same, so swapping backends is straightforward.

Usage:
    from app.rag.bm25_index import build_bm25, bm25_search
    build_bm25(docs)                          # Build index from documents
    results = bm25_search("my query", top_k=5)  # Search
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.core.schemas import Document, RetrievedChunk

# Regex pattern to extract words (alphanumeric sequences) from text
# Used for tokenization: "Hello, world!" -> ["hello", "world"]
_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    """
    Split text into lowercase word tokens for BM25 indexing.

    Simple whitespace + punctuation tokenizer using regex.
    Converts to lowercase for case-insensitive matching.

    Args:
        text: The input text to tokenize.

    Returns:
        list[str]: List of lowercase word tokens.

    Example:
        _tokenize("Hello World! BM25 is great.") -> ["hello", "world", "bm25", "is", "great"]
    """
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """
    An in-memory BM25 search index over document chunks.

    This class wraps the rank_bm25 library to provide a simple interface
    for building an index and searching it.

    Lifecycle:
        1. Create an instance: index = BM25Index()
        2. Build the index:    index.build(documents)
        3. Search:             results = index.search("query", top_k=5)
    """

    def __init__(self) -> None:
        """Initialize an empty BM25 index (must call build() before searching)."""
        self._docs: list[Document] = []       # Store original documents for retrieval
        self._bm25: BM25Okapi | None = None   # The BM25 scoring engine (None until build)

    def build(self, docs: list[Document]) -> None:
        """
        Build the BM25 index from a list of documents.

        Tokenizes each document's content and creates the BM25 scoring model.
        Must be called before search() can return results.

        Args:
            docs: List of Document objects to index. Their content will be tokenized
                  and used to build term frequency / IDF statistics.
        """
        self._docs = docs

        # Tokenize each document's content into word lists
        # e.g., ["the system uses hybrid retrieval"] -> [["the", "system", "uses", "hybrid", "retrieval"]]
        corpus = [_tokenize(d.content) for d in docs]

        # Build the BM25 model from the tokenized corpus
        # BM25Okapi computes IDF weights and prepares for scoring
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """
        Search the BM25 index for documents matching the query keywords.

        Args:
            query: The search query (natural language text).
            top_k: Maximum number of results to return.

        Returns:
            list[RetrievedChunk]: The top matching chunks sorted by BM25 score (descending).
                                 Returns empty list if the index hasn't been built yet.
        """
        # Guard: return empty if index isn't built or has no documents
        if self._bm25 is None or not self._docs:
            return []

        # Score every document against the tokenized query
        # Returns an array of floats, one score per document in the corpus
        scores = self._bm25.get_scores(_tokenize(query))

        # Pair each document with its score, sort by score descending, take top_k
        ranked = sorted(
            zip(self._docs, scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        # Convert to RetrievedChunk objects with BM25 scores
        return [
            RetrievedChunk(
                document_id=doc.id,
                content=doc.content,
                metadata=doc.metadata,
                bm25_score=float(score),
            )
            for doc, score in ranked
        ]


# ---------------------------------------------------------------------------
# Module-level singleton pattern
# ---------------------------------------------------------------------------
# A single BM25Index instance is shared across the application.
# It's populated once during ingestion (scripts/ingest.py) and then
# queried during retrieval (app/rag/retriever.py).
_index = BM25Index()


def build_bm25(docs: list[Document]) -> None:
    """
    Build the module-level BM25 index from a list of documents.

    Called once during document ingestion to populate the in-memory index.

    Args:
        docs: The document chunks to index for BM25 keyword search.
    """
    _index.build(docs)


def bm25_search(query: str, top_k: int) -> list[RetrievedChunk]:
    """
    Search the module-level BM25 index.

    Called during retrieval to find keyword-matching documents.

    Args:
        query: The user's search query.
        top_k: Maximum number of results to return.

    Returns:
        list[RetrievedChunk]: Top matching chunks by BM25 score.
    """
    return _index.search(query, top_k)
