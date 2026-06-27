"""
Agents Package
==============

Implements the agentic layer using LangGraph's ReAct (Reasoning + Acting) pattern.

Key modules:
    - graph.py     : The LangGraph state machine that loops between LLM reasoning and tool execution
    - tools.py     : Tool definitions (knowledge base search, calculator, web search) available to the agent
    - prompts.py   : System and synthesis prompt templates that guide agent behavior
    - safe_math.py : A secure arithmetic evaluator that avoids dangerous eval() calls

The agent autonomously decides WHICH tool to call (or whether to respond directly)
based on the user's question, making it "agentic" rather than a fixed pipeline.
"""
