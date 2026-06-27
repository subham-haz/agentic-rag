"""
RAG (Retrieval-Augmented Generation) Package
=============================================

Implements the full retrieval pipeline that fetches relevant document chunks
before the LLM generates an answer. The pipeline stages are:

    1. **Chunking** (chunking.py)     : Split raw documents into smaller overlapping chunks
    2. **Embeddings** (embeddings.py) : Convert text chunks into dense vector representations
    3. **Vector Store** (vector_store.py) : Store and search vectors using pgvector (PostgreSQL)
    4. **BM25 Index** (bm25_index.py) : Sparse keyword-based retrieval using BM25 algorithm
    5. **Fusion** (fusion.py)         : Combine dense + sparse results with score normalization
    6. **Retriever** (retriever.py)   : Orchestrate the full hybrid retrieval + cross-encoder reranking

The hybrid approach (dense + sparse) captures both semantic meaning AND exact keyword matches,
which is more robust than using either method alone.
"""
