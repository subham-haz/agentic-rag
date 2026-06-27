# Agentic RAG System — Architecture Notes

## Retrieval
The system uses hybrid retrieval. Dense retrieval is performed over a pgvector
collection using OpenAI embeddings. Sparse retrieval uses BM25 (Okapi) over a
tokenized corpus. The two candidate sets are fused by min-max normalizing each
score list and blending them with a configurable alpha weight. A cross-encoder
reranker (ms-marco-MiniLM-L-6-v2) reorders the fused candidates for final
precision before they are handed to the agent.

## Agent
The agent is a LangGraph ReAct-style graph. The agent node is an LLM bound to
three tools: knowledge_base_search (hybrid retrieval), calculator (safe
arithmetic), and web_search (a stub for a live web provider). A conditional edge
routes back to the tool node whenever the model emits tool calls, and terminates
when it produces a final answer. The system prompt forces retrieval before
answering and forbids fabrication.

## Observability
Observability is implemented with Langfuse. A LangChain callback handler streams
spans for every LLM call, tool call, and graph node. Retrieval is wrapped in an
explicit span recording the number of vector hits, BM25 hits, fused candidates,
and the returned document ids. Evaluation metrics and end-user feedback are
attached to traces as scores, closing the loop between production traffic and
quality measurement.

## Evaluation
Evaluation uses RAGAS-style metrics implemented as LLM-as-judge: faithfulness,
answer relevancy, context precision, and context recall. The harness runs the
agent over a dataset, computes metrics, attaches scores to the corresponding
Langfuse traces, and can push the dataset to Langfuse for repeatable experiment
runs.
