"""
Observability Package
=====================

Provides end-to-end tracing and scoring using Langfuse, an open-source LLM
observability platform. This package wraps all Langfuse interactions so the
rest of the codebase never imports Langfuse directly.

Key module:
    - langfuse_client.py : Langfuse client initialization, span management, score attachment,
                           and LangChain callback handler for automatic tracing

Design: The observability layer degrades gracefully — if Langfuse keys are not
configured or the package is not installed, all tracing becomes a no-op and the
application continues to work normally without any errors.
"""
