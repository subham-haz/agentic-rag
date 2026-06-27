"""
Prompt Templates for the Agent
================================

This module stores all prompt templates used by the LangGraph agent.
Centralizing prompts here (instead of scattering them across the codebase) makes
them easy to find, review, and iterate on.

Two prompts are defined:

1. AGENT_SYSTEM_PROMPT:
   The system-level instructions that tell the LLM HOW to behave.
   This is injected at the start of every conversation as a SystemMessage.
   Key rules it enforces:
       - Always search the knowledge base before answering (prevents hallucination)
       - Use the calculator for arithmetic (prevents math errors)
       - Only use web search when the knowledge base lacks the info
       - Cite sources using [doc:<id>] markers
       - Never fabricate information — say "I don't know" instead

2. ANSWER_SYNTHESIS_PROMPT:
   A template for generating answers from retrieved context.
   Uses {context} and {question} placeholders that get filled at runtime.
   This is used when we want to explicitly control how context is presented
   to the LLM (as opposed to letting the agent decide via tool calls).
"""

# ---------------------------------------------------------------------------
# System Prompt — Controls the agent's overall behavior
# ---------------------------------------------------------------------------
# This prompt is sent as a SystemMessage at the beginning of every conversation.
# It establishes the agent's identity, rules, and guardrails.
#
# Key design decisions:
#   - Rule 1 (MUST call knowledge_base_search): Prevents the LLM from answering
#     purely from its training data, which could be outdated or wrong.
#   - Rule 4 (cite sources): Makes the system transparent and verifiable.
#   - Rule 5 (never fabricate): The most important guardrail against hallucination.
# ---------------------------------------------------------------------------
AGENT_SYSTEM_PROMPT = """You are a precise, production-grade research assistant.

Operating rules:
1. For any question that could be answered by internal documents, you MUST call
   `knowledge_base_search` before answering. Do not answer from memory alone.
2. Use `calculator` for any arithmetic rather than computing mentally.
3. Use `web_search` only when the knowledge base clearly lacks the information and
   the question requires current/external facts.
4. Ground every factual claim in retrieved context. If the context does not
   contain the answer, say so explicitly — never fabricate.
5. Cite sources inline using the [doc:<id>] markers present in retrieved context.

Be concise and accurate. Prefer "I don't have that information" over guessing.
"""

# ---------------------------------------------------------------------------
# Answer Synthesis Prompt — For generating answers from retrieved context
# ---------------------------------------------------------------------------
# This template is used when we want to bypass the agent loop and directly
# synthesize an answer from a set of retrieved context chunks.
#
# The {context} placeholder is filled with the retrieved document chunks.
# The {question} placeholder is filled with the user's original question.
# ---------------------------------------------------------------------------
ANSWER_SYNTHESIS_PROMPT = """Using only the context below, answer the question.
Cite supporting documents with their [doc:<id>] markers.

Context:
{context}

Question: {question}
"""
