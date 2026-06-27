"""
Agent Tools — Functions the LLM Can Call
==========================================

This module defines the tools (functions) that the LangGraph agent can
autonomously decide to call during its ReAct reasoning loop.

What are "tools" in the agent context?
    Tools are functions that the LLM can invoke by generating a structured
    tool call (JSON with function name + arguments). The agent framework
    then executes the function and returns the result to the LLM.

    This is what makes the system "agentic" — the LLM DECIDES which tool to use
    based on the user's question, rather than following a hardcoded pipeline.

Available tools:

    1. knowledge_base_search(query):
       Searches the internal document knowledge base using hybrid retrieval
       (vector + BM25 + fusion + reranking). This is the primary tool for
       answering questions about internal/company documents.

    2. calculator(expression):
       Safely evaluates arithmetic expressions. The LLM should use this
       instead of trying to do mental math (which LLMs are bad at).

    3. web_search(query):
       Stub for searching the public web. In production, this would be wired
       to a service like Tavily or SerpAPI. Currently returns a placeholder.

The @tool decorator from LangChain:
    - Converts a regular Python function into a LangChain Tool object
    - Uses the function's docstring as the tool description (shown to the LLM)
    - Automatically generates the input schema from the function signature
    - The LLM reads these descriptions to decide which tool to call

Usage:
    # The agent uses ALL_TOOLS when binding tools to the LLM
    from app.agents.tools import ALL_TOOLS
"""

from __future__ import annotations

from langchain_core.tools import tool

from app.agents.safe_math import evaluate_expression
from app.core.logging_config import get_logger
from app.rag.retriever import hybrid_retrieve

logger = get_logger(__name__)


@tool
def knowledge_base_search(query: str) -> str:
    """Search the internal knowledge base for relevant context. Use this for any
    question that may be answered by company/internal documents."""
    # Call the hybrid retrieval pipeline (vector + BM25 + fusion + rerank)
    chunks = hybrid_retrieve(query)

    # If no relevant documents found, tell the agent explicitly
    if not chunks:
        return "No relevant documents found."

    # Format each chunk with its document ID and source for citation tracking
    # The [doc:<id>] markers are used by the agent to cite sources in its answer
    return "\n\n".join(
        f"[doc:{c.document_id} | source:{c.metadata.get('source', 'n/a')}]\n{c.content}"
        for c in chunks
    )


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression (e.g. '12.5 * (3 + 4)')."""
    # Delegates to safe_math.py which uses AST parsing instead of dangerous eval()
    return evaluate_expression(expression)


@tool
def web_search(query: str) -> str:
    """Search the public web for current information not in the knowledge base.
    (Stub: wire in Tavily/SerpAPI in production.)"""
    # Log the query for debugging (helps track what queries hit the web search fallback)
    logger.info("web_search stub called for: %s", query)

    # Placeholder response — in production, replace with actual web search API call
    return (
        f"[web_search stub] No live provider configured. "
        f"Would search the web for: '{query}'."
    )


# ---------------------------------------------------------------------------
# Tool Registry — List of all tools available to the agent
# ---------------------------------------------------------------------------
# The agent's LLM is "bound" to these tools, meaning it can generate
# structured calls to any of them during its reasoning loop.
# Add new tools to this list to make them available to the agent.
# ---------------------------------------------------------------------------
ALL_TOOLS = [knowledge_base_search, calculator, web_search]
