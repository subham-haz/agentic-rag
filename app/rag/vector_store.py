"""
pgvector-backed Vector Store
==============================

This module wraps the pgvector PostgreSQL extension for storing and searching
document embeddings (dense vectors).

What is pgvector?
    pgvector is a PostgreSQL extension that adds vector similarity search capabilities.
    It stores embeddings as columns in a PostgreSQL table and supports efficient
    similarity search using indexes (IVFFlat or HNSW).

How it fits in the RAG pipeline:
    1. During INGESTION: Documents are embedded and stored via add_documents()
    2. During RETRIEVAL: The user's query is embedded, and the most similar
       document vectors are found via vector_search()

    The similarity metric used is cosine similarity (higher = more similar).

Architecture note:
    We use LangChain's PGVector wrapper which handles:
        - Automatic table creation and schema management
        - Embedding computation before storage
        - Similarity search with relevance scoring

Usage:
    from app.rag.vector_store import add_documents, vector_search
    add_documents(docs)                        # Store documents
    results = vector_search("my query", top_k=5)  # Search for similar docs
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.documents import Document as LCDocument
from langchain_postgres import PGVector

from app.core.config import get_settings
from app.core.logging_config import get_logger
from app.core.schemas import Document, RetrievedChunk
from app.rag.embeddings import get_embeddings

logger = get_logger(__name__)


@lru_cache
def get_vector_store() -> PGVector:
    """
    Create and return a cached pgvector store instance.

    The store connects to PostgreSQL and manages a collection (table) of
    document embeddings. Uses @lru_cache to ensure only one connection
    is created for the lifetime of the application.

    Returns:
        PGVector: A LangChain PGVector store connected to the configured database.
    """
    settings = get_settings()
    return PGVector(
        embeddings=get_embeddings(),               # The embedding model to use
        collection_name=settings.collection_name,  # Table/collection name (default: "documents")
        connection=settings.pg_connection_string,   # PostgreSQL connection URL
        use_jsonb=True,                             # Store metadata as JSONB for efficient querying
    )


def add_documents(docs: list[Document]) -> None:
    """
    Index a list of Document chunks into the pgvector store.

    This function:
        1. Converts our Document objects to LangChain Document format
        2. Computes embeddings for each chunk (via OpenAI API)
        3. Stores the embeddings + text + metadata in PostgreSQL

    Args:
        docs: List of Document objects to index. Each must have an id, content, and metadata.
    """
    store = get_vector_store()

    # Convert our Document schema to LangChain's Document format
    # LangChain expects 'page_content' (not 'content') and stores metadata separately
    lc_docs = [
        LCDocument(page_content=d.content, metadata={**d.metadata, "doc_id": d.id})
        for d in docs
    ]

    # Use the document IDs to enable upsert (update if exists, insert if new)
    ids = [d.id for d in docs]

    # This call embeds all documents and stores them in PostgreSQL
    store.add_documents(lc_docs, ids=ids)
    logger.info("Indexed %d chunks into pgvector.", len(docs))


def vector_search(query: str, top_k: int) -> list[RetrievedChunk]:
    """
    Search for the most semantically similar document chunks to the query.

    This function:
        1. Embeds the query text into a vector (via OpenAI API)
        2. Finds the top_k most similar document vectors using cosine similarity
        3. Returns them as RetrievedChunk objects with their similarity scores

    Args:
        query: The user's search query (natural language text).
        top_k: Maximum number of results to return.

    Returns:
        list[RetrievedChunk]: The top matching chunks, sorted by relevance score (descending).
    """
    store = get_vector_store()

    # similarity_search_with_relevance_scores returns (Document, score) tuples
    # where score is the cosine similarity (0 to 1, higher = more relevant)
    results = store.similarity_search_with_relevance_scores(query, k=top_k)

    # Convert results to our RetrievedChunk schema
    chunks: list[RetrievedChunk] = []
    for doc, score in results:
        chunks.append(
            RetrievedChunk(
                document_id=doc.metadata.get("doc_id", ""),
                content=doc.page_content,
                metadata=doc.metadata,
                vector_score=float(score),  # Store the similarity score for later fusion
            )
        )
    return chunks
