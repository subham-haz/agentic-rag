"""
Agentic RAG Application Package
================================

This is the root package for the Agentic RAG (Retrieval-Augmented Generation) system.

The application is organized into the following sub-packages:
    - core/          : Configuration, schemas, and logging setup
    - rag/           : Retrieval pipeline (embeddings, vector store, BM25, fusion, reranking)
    - agents/        : LangGraph-based agentic loop with tool calling
    - evaluation/    : RAGAS-style LLM-as-judge evaluation metrics
    - observability/ : Langfuse tracing and scoring integration
    - api/           : FastAPI web service exposing the agent via REST endpoints
"""
