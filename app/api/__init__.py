"""
API Package
===========

Exposes the Agentic RAG system as a REST API using FastAPI.

Key module:
    - main.py : Defines three endpoints:
        - POST /chat     : Send a question, get an AI-generated answer with citations
        - POST /feedback : Attach user feedback (thumbs up/down) to a trace for quality tracking
        - GET  /health   : Health check returning system status and Langfuse connectivity
"""
