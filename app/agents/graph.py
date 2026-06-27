"""
LangGraph Agent — The Agentic Reasoning Loop
===============================================

This module implements the core agent using LangGraph's StateGraph.
The agent follows the ReAct (Reasoning + Acting) pattern:

    1. REASON: The LLM reads the conversation and decides what to do
    2. ACT:    If it decided to call a tool, execute the tool and get results
    3. REPEAT: Feed tool results back to the LLM for further reasoning
    4. STOP:   When the LLM generates a final answer (no more tool calls)

Graph shape (visual representation):

    ┌───────┐       ┌───────────┐       ┌───────┐
    │ START │──────▶│   agent   │──────▶│  END  │  (if no tool calls)
    └───────┘       └─────┬─────┘       └───────┘
                          │
                    (has tool calls?)
                          │ yes
                          ▼
                    ┌───────────┐
                    │   tools   │──────▶ back to agent
                    └───────────┘

Key concepts:
    - StateGraph: A directed graph where nodes are functions and edges are transitions
    - AgentState: The shared state (conversation messages) passed between nodes
    - ToolNode:   A prebuilt LangGraph node that executes tool calls and returns results
    - Conditional Edge: Routes to "tools" if the LLM made tool calls, or to END if not

Every LLM call, tool execution, and graph transition is traced to Langfuse
for full observability of the agent's reasoning process.
"""

from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.agents.prompts import AGENT_SYSTEM_PROMPT
from app.agents.tools import ALL_TOOLS
from app.core.config import get_settings
from app.core.logging_config import get_logger
from app.core.schemas import ChatResponse, Citation
from app.observability.langfuse_client import get_callback_handler

logger = get_logger(__name__)


class AgentState(TypedDict):
    """
    The state object passed between all nodes in the agent graph.

    Contains the conversation history as a list of messages (system, human, AI, tool).
    The `add_messages` annotation tells LangGraph to APPEND new messages to the list
    (rather than replacing it), preserving the full conversation history.

    Attributes:
        messages: The full conversation history including system prompt, user messages,
                  AI responses, and tool call results. New messages are appended via
                  the add_messages reducer.
    """
    messages: Annotated[list[AnyMessage], add_messages]


@lru_cache
def _get_llm() -> ChatOpenAI:
    """
    Create and cache the LLM client with tools bound to it.

    This function:
        1. Creates a ChatOpenAI instance configured from settings
        2. Binds ALL_TOOLS to it (tells the LLM what tools are available)
        3. Caches the result so we only create one LLM client

    The .bind_tools() call gives the LLM the JSON schemas of all tools,
    so it knows each tool's name, description, and expected parameters.

    Returns:
        ChatOpenAI: An LLM client that can generate tool calls.
    """
    settings = get_settings()
    return ChatOpenAI(
        model=settings.llm_model,             # e.g., "gpt-4o-mini"
        temperature=settings.llm_temperature, # 0.0 for deterministic answers
        api_key=settings.openai_api_key,
    ).bind_tools(ALL_TOOLS)  # Make all tools available for the LLM to call


def _agent_node(state: AgentState) -> dict:
    """
    The "agent" node — sends the conversation to the LLM and gets a response.

    This is the REASONING step of the ReAct loop. The LLM looks at:
        - The system prompt (rules for behavior)
        - The conversation history (user question + any prior tool results)
    And decides either:
        - To call a tool (generates a tool_call in its response)
        - To produce a final answer (generates plain text)

    Args:
        state: The current agent state containing the message history.

    Returns:
        dict: A dictionary with the new message to append to the state.
              The message is either an AI response or an AI response with tool calls.
    """
    # Send all messages to the LLM and get its response
    response = _get_llm().invoke(state["messages"])

    # Return the response as a new message to be appended to the state
    return {"messages": [response]}


def _should_continue(state: AgentState) -> str:
    """
    Conditional edge function — decides whether the agent loop should continue.

    Checks the LAST message in the conversation:
        - If it contains tool_calls → route to "tools" node (execute the tools)
        - If it doesn't → route to END (the agent has produced a final answer)

    This is what creates the ReAct loop: the agent keeps going back and forth
    between reasoning (agent node) and acting (tools node) until it's ready
    to answer.

    Args:
        state: The current agent state containing the message history.

    Returns:
        str: Either "tools" (continue the loop) or END (finish).
    """
    last = state["messages"][-1]

    # Check if the LLM's response contains any tool calls
    if getattr(last, "tool_calls", None):
        return "tools"  # Route to the tools node to execute the calls

    return END  # No tool calls = the LLM produced a final answer


@lru_cache
def build_agent():
    """
    Build and compile the LangGraph agent graph (cached singleton).

    Constructs the state machine with:
        - "agent" node: The LLM reasoning step
        - "tools" node: The tool execution step (uses LangGraph's prebuilt ToolNode)
        - Conditional edges: Routes between agent↔tools based on tool_calls presence

    The compiled graph is a callable that takes an initial state and runs the
    full ReAct loop until the agent produces a final answer.

    Returns:
        CompiledGraph: A compiled LangGraph that can be invoked with agent.invoke(state).
    """
    # Create a new state graph with AgentState as the shared state type
    graph = StateGraph(AgentState)

    # Add the two nodes: "agent" (LLM reasoning) and "tools" (tool execution)
    graph.add_node("agent", _agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))  # ToolNode auto-executes tool calls

    # Define the edges (transitions between nodes):

    # START -> agent: Every conversation begins with the agent reasoning
    graph.add_edge(START, "agent")

    # agent -> tools OR END: Conditional based on whether tools were called
    graph.add_conditional_edges("agent", _should_continue, {"tools": "tools", END: END})

    # tools -> agent: After executing tools, go back to the agent for more reasoning
    graph.add_edge("tools", "agent")

    # Compile the graph into an executable
    compiled = graph.compile()
    logger.info("Agent graph compiled.")
    return compiled


# ---------------------------------------------------------------------------
# Citation Extraction
# ---------------------------------------------------------------------------
# Regex pattern to find document citations in the format [doc:<id>]
# Used to extract which sources the agent referenced in its answer
# ---------------------------------------------------------------------------
_CITATION_RE = re.compile(r"\[doc:([^\s|\]]+)")


def _extract_citations(messages: list[AnyMessage]) -> list[Citation]:
    """
    Extract document citations from tool output messages.

    Scans all ToolMessage content for [doc:<id>] patterns and creates
    Citation objects with the document ID and a snippet of the content.

    This allows the API response to include a list of sources that
    the agent's answer is based on, enabling source verification.

    Args:
        messages: The full conversation history from the agent run.

    Returns:
        list[Citation]: Deduplicated list of cited documents with snippets.
    """
    citations: dict[str, Citation] = {}

    for msg in messages:
        # Only look at ToolMessage (results from tool calls)
        if isinstance(msg, ToolMessage):
            content = str(msg.content)

            # Find all [doc:<id>] patterns in the tool output
            for doc_id in _CITATION_RE.findall(content):
                # Take the first 200 chars as a snippet for the citation
                snippet = content[:200]

                # Use setdefault to deduplicate (first occurrence wins)
                citations.setdefault(
                    doc_id, Citation(document_id=doc_id, snippet=snippet)
                )

    return list(citations.values())


def _tools_used(messages: list[AnyMessage]) -> list[str]:
    """
    Extract the names of all tools that were called during the agent run.

    Scans the conversation for messages with tool_calls and collects
    the unique tool names in order of first use.

    Args:
        messages: The full conversation history from the agent run.

    Returns:
        list[str]: Ordered list of unique tool names used (e.g., ["knowledge_base_search", "calculator"]).
    """
    used: list[str] = []

    for msg in messages:
        # Check each message for tool_calls (AI messages that invoked tools)
        for call in getattr(msg, "tool_calls", []) or []:
            # Handle both dict and object formats for tool calls
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)

            # Add to list if not already present (maintain insertion order, deduplicate)
            if name and name not in used:
                used.append(name)

    return used


def run_agent(
    query: str, session_id: str | None = None, user_id: str | None = None
) -> ChatResponse:
    """
    Run the full agent pipeline: query -> ReAct loop -> structured response.

    This is the main entry point for processing user questions. It:
        1. Builds the initial state with system prompt + user query
        2. Configures Langfuse tracing (if available)
        3. Runs the agent graph (which may loop through multiple tool calls)
        4. Extracts the final answer, citations, tools used, and timing
        5. Returns a structured ChatResponse

    Args:
        query:      The user's natural language question.
        session_id: Optional session ID for Langfuse conversation grouping.
        user_id:    Optional user ID for Langfuse user tracking.

    Returns:
        ChatResponse: The structured response containing the answer, citations,
                      tools used, trace ID (for Langfuse), and latency in milliseconds.
    """
    # Start timing the request for latency measurement
    start = time.perf_counter()

    # Get the compiled agent graph (cached singleton)
    agent = build_agent()

    # Configure Langfuse tracing (if available and keys are set)
    config: dict = {}
    handler = get_callback_handler()
    if handler is not None:
        config["callbacks"] = [handler]  # Attach Langfuse callback for tracing
        config["metadata"] = {
            "langfuse_session_id": session_id,  # Group traces into sessions
            "langfuse_user_id": user_id,        # Track which user made the request
            "langfuse_tags": ["agentic-rag"],   # Tag for filtering in Langfuse dashboard
        }

    # Build the initial conversation state with system prompt + user question
    init = {
        "messages": [
            SystemMessage(content=AGENT_SYSTEM_PROMPT),  # Agent behavior rules
            HumanMessage(content=query),                  # The user's actual question
        ]
    }

    # Run the agent graph — this executes the full ReAct loop
    # The graph will loop between agent↔tools until a final answer is produced
    result = agent.invoke(init, config=config)

    # Extract results from the completed conversation
    messages = result["messages"]
    answer = str(messages[-1].content)  # The last message is the final answer
    latency = (time.perf_counter() - start) * 1000  # Convert to milliseconds

    # Try to get the Langfuse trace ID for observability linking
    trace_id = None
    if handler is not None:
        try:
            from langfuse import get_client
            trace_id = get_client().get_current_trace_id()
        except Exception:
            trace_id = None

    # Build and return the structured response
    return ChatResponse(
        answer=answer,
        citations=_extract_citations(messages),
        tools_used=_tools_used(messages),
        trace_id=trace_id,
        latency_ms=round(latency, 2),
    )
