"""
Langfuse Observability Layer
==============================

This module is the SINGLE source of truth for all Langfuse interactions.
No other module in the codebase imports Langfuse directly — they all go
through this wrapper. This design provides:

    1. **Graceful degradation**: If Langfuse keys are missing or the package isn't
       installed, everything no-ops silently. The app works fine without tracing.
    2. **Testability**: Tests can run without external services.
    3. **Centralized config**: One place to manage Langfuse client lifecycle.

What is Langfuse?
    Langfuse is an open-source LLM observability platform that provides:
        - **Traces**: End-to-end request tracking (like Jaeger but for LLM apps)
        - **Spans**: Sub-steps within a trace (retrieval, LLM call, tool execution)
        - **Scores**: Numeric metrics attached to traces (eval scores, user feedback)
        - **Sessions**: Grouping traces into conversations
        - **Datasets**: Test sets for repeatable evaluation runs

    Think of it as "Datadog/New Relic but specifically designed for AI applications."

Key functions provided:
    - get_langfuse()           : Get the Langfuse client (or None if disabled)
    - get_callback_handler()   : Get a LangChain callback for automatic tracing
    - trace_span()             : Context manager for creating observability spans
    - score_trace()            : Attach a numeric score to a trace
    - flush()                  : Ensure all pending events are sent to Langfuse
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator

from app.core.config import get_settings
from app.core.logging_config import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Conditional Langfuse Import
# ---------------------------------------------------------------------------
# We try to import Langfuse, but if it's not installed, we set a flag and
# all tracing functions become no-ops. This means:
#   - In production: Langfuse is installed, tracing works fully
#   - In tests/local dev: Langfuse can be omitted, app still runs
# ---------------------------------------------------------------------------
try:
    from langfuse import Langfuse, get_client
    from langfuse.langchain import CallbackHandler

    _LANGFUSE_AVAILABLE = True
except ImportError:  # pragma: no cover
    Langfuse = None  # type: ignore
    get_client = None  # type: ignore
    CallbackHandler = None  # type: ignore
    _LANGFUSE_AVAILABLE = False


@lru_cache
def get_langfuse() -> Any | None:
    """
    Return a configured Langfuse client, or None when disabled/unavailable.

    This function checks three conditions before creating a client:
        1. Is Langfuse enabled in settings? (langfuse_enabled flag)
        2. Is the langfuse package installed?
        3. Are the API keys configured?

    If any check fails, returns None and logs a warning explaining why.
    The @lru_cache ensures the client is created only once (singleton).

    Returns:
        Langfuse | None: A configured Langfuse client, or None if tracing is disabled.
    """
    settings = get_settings()

    # Check 1: Is tracing explicitly disabled in config?
    if not settings.langfuse_enabled:
        logger.info("Langfuse disabled via config.")
        return None

    # Check 2: Is the langfuse package installed?
    if not _LANGFUSE_AVAILABLE:
        logger.warning("langfuse package not installed; tracing is a no-op.")
        return None

    # Check 3: Are the API keys provided?
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        logger.warning("Langfuse keys missing; tracing is a no-op.")
        return None

    # All checks passed — create the Langfuse client
    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
        environment=settings.environment,  # Tags traces with dev/staging/prod
    )
    logger.info("Langfuse client initialized (host=%s).", settings.langfuse_host)
    return client


def get_callback_handler() -> Any | None:
    """
    Get a LangChain/LangGraph callback handler that streams spans to Langfuse.

    LangChain callbacks are hooks that fire on every LLM call, tool call,
    chain start/end, etc. The Langfuse CallbackHandler automatically creates
    spans for each of these events, providing zero-code tracing.

    Returns:
        CallbackHandler | None: A Langfuse callback handler, or None if Langfuse is disabled.
    """
    if not _LANGFUSE_AVAILABLE or get_langfuse() is None:
        return None
    return CallbackHandler()


@contextmanager
def trace_span(
    name: str,
    *,
    input: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """
    Create a Langfuse trace span as a context manager.

    A span represents a single step/operation within a trace. Use this to
    instrument custom operations (like the hybrid retrieval pipeline) that
    aren't automatically traced by the LangChain callback handler.

    If Langfuse is not available, this context manager yields None and does nothing.
    Errors within the span are recorded on the span itself before being re-raised.

    Args:
        name:     Name of the span (e.g., "hybrid_retrieve"). Shows up in the Langfuse UI.
        input:    Optional input data to record on the span (e.g., {"query": "..."}).
        metadata: Optional metadata to attach (e.g., {"top_k": 5, "alpha": 0.5}).

    Yields:
        The Langfuse span object (or None if Langfuse is disabled).
        You can call span.update(output=...) to record results.

    Example:
        with trace_span("my_operation", input={"query": q}) as span:
            result = do_something(q)
            if span:
                span.update(output={"result_count": len(result)})
    """
    client = get_langfuse()

    # No-op if Langfuse is not available
    if client is None:
        yield None
        return

    # Create a span and yield it to the caller
    with client.start_as_current_span(name=name, input=input, metadata=metadata) as span:
        try:
            yield span
        except Exception as exc:
            # Record the error on the span before re-raising
            span.update(level="ERROR", status_message=str(exc))
            raise


def score_trace(
    trace_id: str, name: str, value: float, comment: str | None = None
) -> None:
    """
    Attach a numeric score to a Langfuse trace.

    Scores are how you track quality in Langfuse. They can represent:
        - Evaluation metrics (faithfulness=0.95, relevancy=0.88)
        - User feedback (user_feedback=1.0 for thumbs up, 0.0 for thumbs down)
        - Any custom metric you want to track

    Args:
        trace_id: The ID of the Langfuse trace to attach the score to.
        name:     The name of the score (e.g., "faithfulness", "user_feedback").
        value:    The numeric score value (typically 0.0 to 1.0).
        comment:  Optional text explanation for the score.
    """
    client = get_langfuse()
    if client is None:
        return
    client.create_score(trace_id=trace_id, name=name, value=value, comment=comment)


def flush() -> None:
    """
    Flush any pending Langfuse events to the server.

    Langfuse batches events for efficiency. Call flush() at application shutdown
    or after evaluation runs to ensure all events are persisted before the
    process exits.
    """
    client = get_langfuse()
    if client is not None:
        client.flush()
