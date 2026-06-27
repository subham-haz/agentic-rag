"""
Embedding Client Wrapper
=========================

This module provides a singleton OpenAI embedding client used to convert
text into dense vector representations (arrays of numbers).

What are embeddings?
    Embeddings are numerical representations of text where similar meanings
    produce similar vectors. For example:
        - "dog" and "puppy" -> vectors close together (high cosine similarity)
        - "dog" and "spaceship" -> vectors far apart (low cosine similarity)

    This is the foundation of semantic/dense retrieval: we embed the user's query
    and find document chunks whose embeddings are closest to it.

The @lru_cache ensures we create only ONE embedding client and reuse it,
avoiding repeated initialization and API key validation.

Usage:
    from app.rag.embeddings import get_embeddings
    embeddings = get_embeddings()
    vector = embeddings.embed_query("What is RAG?")  # Returns a list of floats
"""

from __future__ import annotations

from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from app.core.config import get_settings


@lru_cache
def get_embeddings() -> OpenAIEmbeddings:
    """
    Create and return a cached OpenAI embeddings client.

    Uses the embedding model specified in settings (default: "text-embedding-3-small").
    The client is created once and cached for the lifetime of the application.

    Returns:
        OpenAIEmbeddings: A LangChain-compatible embedding client that can convert
                         text to vectors via the OpenAI API.
    """
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,       # Which embedding model to use
        api_key=settings.openai_api_key,      # OpenAI API key for authentication
    )
