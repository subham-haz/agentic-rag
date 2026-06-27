# Interview Preparation Guide

## Role: Associate — GenAI and Agentic AI Engineer | PwC GCC Advisory, Bangalore

> This document is organized by topic area. Each section contains likely interview questions,
> what the interviewer is looking for, and how to connect your answer to **this Agentic RAG project**.

---

## Table of Contents

1. [Project Walkthrough Questions](#1-project-walkthrough-questions)
2. [RAG (Retrieval-Augmented Generation) Deep Dive](#2-rag-retrieval-augmented-generation-deep-dive)
3. [Agentic AI & LangGraph](#3-agentic-ai--langgraph)
4. [LLM Fundamentals](#4-llm-fundamentals)
5. [Vector Databases & Embeddings](#5-vector-databases--embeddings)
6. [Evaluation & Quality Metrics](#6-evaluation--quality-metrics)
7. [Observability & Production Readiness](#7-observability--production-readiness)
8. [Prompt Engineering](#8-prompt-engineering)
9. [System Design & Architecture](#9-system-design--architecture)
10. [Python & Software Engineering](#10-python--software-engineering)
11. [Consulting & PwC-Specific Questions](#11-consulting--pwc-specific-questions)
12. [Behavioral / Situational Questions](#12-behavioral--situational-questions)

---

## 1. Project Walkthrough Questions

These are almost guaranteed. The interviewer will ask you to walk through your project.

### Q1.1: "Walk me through your Agentic RAG project. What does it do and why did you build it?"

**What they want to hear:** Clear, structured explanation showing you understand every layer.

**Your answer framework:**
- **What:** A production-grade RAG system with agentic capabilities — the LLM autonomously decides which tools to call (knowledge base search, calculator, web search) rather than following a hardcoded pipeline.
- **Why agentic:** Traditional RAG always retrieves + answers. An agent can skip retrieval for math questions, combine multiple tools, and reason about which approach fits best.
- **Architecture layers:** API (FastAPI) → Agent (LangGraph ReAct loop) → Tools → Hybrid Retrieval (pgvector + BM25 + fusion + cross-encoder rerank) → Evaluation (RAGAS-style LLM-as-judge) → Observability (Langfuse end-to-end tracing).
- **Key differentiator:** Hybrid retrieval (not just vector search), LLM-as-judge evaluation built from first principles, and full observability with Langfuse closing the feedback loop.

### Q1.2: "Why did you choose hybrid retrieval instead of just vector search?"

**Answer:**
- Vector search excels at **semantic** similarity (synonyms, paraphrases) but struggles with **exact keyword** matching for technical terms, acronyms, or rare tokens.
- BM25 excels at **exact keyword** matching but misses semantic connections.
- Example: Query "pgvector configuration" — BM25 catches the exact term "pgvector" even if the embedding model doesn't understand it well.
- Fusion with min-max normalization + configurable alpha blending gives the best of both worlds.
- The cross-encoder reranker then reorders the fused candidates for final precision.
- **Project reference:** See `app/rag/retriever.py` for the full pipeline, `app/rag/fusion.py` for score normalization.

### Q1.3: "What design decisions would you defend in this project?"

**Answer (pick 2-3):**
1. **Hybrid > pure vector:** As explained above — catches both semantic and keyword matches.
2. **LLM-as-judge metrics from first principles** instead of just using the `ragas` black-box library — the scoring logic in `app/evaluation/metrics.py` is transparent, tunable, and interview-defensible.
3. **Pure logic separation:** `fusion.py` and `safe_math.py` are pure functions with zero external dependencies, so they can be unit tested without any database or API calls.
4. **Graceful degradation for observability:** Langfuse is optional — if keys are missing, tracing becomes a no-op. The app works perfectly without external tracing services.
5. **Safe math evaluator using AST parsing** instead of `eval()` — prevents code injection attacks while still allowing arithmetic.

### Q1.4: "What would you improve if you had more time?"

**Answer:**
- Add **streaming support** (SSE/WebSocket) for real-time token delivery.
- Replace the in-memory BM25 with **PostgreSQL full-text search** (tsvector) for persistence across restarts.
- Add **conversation memory** using LangGraph's checkpointing for multi-turn chat.
- Wire up the **web_search** stub with a real provider (Tavily or SerpAPI).
- Add **guardrails** (input/output moderation) for content safety.
- Implement **caching** (semantic cache) to reduce latency and API costs for repeated queries.
- Add **authentication and rate limiting** for production deployment.

---

## 2. RAG (Retrieval-Augmented Generation) Deep Dive

### Q2.1: "What is RAG and why is it needed?"

**Answer:**
- RAG = Retrieval-Augmented Generation. Instead of relying solely on the LLM's training data (which can be outdated or hallucinate), we first **retrieve** relevant documents from a knowledge base, then **augment** the LLM's prompt with that context, so it **generates** an answer grounded in real data.
- Why needed: LLMs have knowledge cutoff dates, can't access private/enterprise data, and hallucinate when they don't know something. RAG solves all three problems.

### Q2.2: "Explain the chunking strategy. Why 800 characters with 120 overlap?"

**Answer:**
- Documents are too long to fit in the LLM's context window and too coarse for precise retrieval.
- **Chunk size (800):** A balance — small enough for precise retrieval (find the exact relevant paragraph) but large enough to contain meaningful context. Too small = incomplete info. Too large = diluted relevance signal.
- **Overlap (120):** Prevents information loss at chunk boundaries. Without overlap, a key sentence split across two chunks would be truncated in both.
- **RecursiveCharacterTextSplitter:** Tries to split at natural boundaries (paragraphs → lines → sentences → words) to keep semantically related text together.
- **Project reference:** See `app/rag/chunking.py`.

### Q2.3: "Explain min-max normalization for score fusion."

**Answer:**
- Vector scores are cosine similarities (0 to 1). BM25 scores are TF-IDF based (0 to infinity). They're on **different scales** and can't be directly compared.
- Min-max normalization maps each score list to [0, 1]: `normalized = (value - min) / (max - min)`.
- Then we blend: `hybrid = alpha * vector_norm + (1 - alpha) * bm25_norm`.
- alpha=0.5 gives equal weight; tunable based on the domain.
- **Project reference:** See `app/rag/fusion.py` — the `minmax()` and `fuse()` functions.

### Q2.4: "What is a cross-encoder reranker and why use it?"

**Answer:**
- A **bi-encoder** (used in vector search) encodes query and document separately, then compares their vectors. Fast (can pre-encode all documents) but less accurate.
- A **cross-encoder** encodes query AND document together as a single input, allowing cross-attention between them. Much more accurate but too slow to run on the entire corpus.
- **Strategy:** Use the fast bi-encoder for initial retrieval (top_k candidates), then the accurate cross-encoder to rerank just those candidates (top_n final results).
- **Model used:** `cross-encoder/ms-marco-MiniLM-L-6-v2` — trained on MS MARCO passage ranking, lightweight enough for CPU inference.
- **Project reference:** See `_rerank()` in `app/rag/retriever.py`.

### Q2.5: "What is Reciprocal Rank Fusion (RRF) and how does it compare to your approach?"

**Answer:**
- RRF is an alternative fusion method: `score = Σ 1/(k + rank_i)` where rank_i is the document's rank in each result list and k is a constant (usually 60).
- RRF is simpler — it only needs rank positions, not raw scores. It's also more robust to score distribution differences.
- Min-max fusion (our approach) uses actual score values, which can be more informative but requires normalization.
- Both are valid; our approach is more tunable via the alpha parameter.

---

## 3. Agentic AI & LangGraph

### Q3.1: "What makes a system 'agentic' versus a regular RAG pipeline?"

**Answer:**
- A **regular RAG pipeline** follows a fixed flow: always retrieve → always synthesize. No decision-making.
- An **agentic system** gives the LLM autonomy to **decide** what to do: which tools to call, in what order, how many times, or whether to respond directly.
- In our system, the LLM can choose between `knowledge_base_search`, `calculator`, and `web_search` — or answer directly if no tools are needed.
- **Key paradigm:** ReAct (Reasoning + Acting) — the LLM alternates between thinking about what to do and taking action.
- **Project reference:** The agent graph in `app/agents/graph.py`.

### Q3.2: "Explain the ReAct pattern and how your agent implements it."

**Answer:**
- ReAct = Reason + Act. The LLM:
  1. **Reasons** about the question and the current state
  2. **Acts** by calling a tool (or producing a final answer)
  3. **Observes** the tool result
  4. Repeats until it has enough information to answer
- In our LangGraph implementation:
  - **Agent node:** Sends messages to the LLM, which either produces a tool call or a final answer.
  - **Tools node:** Executes the tool call and returns results.
  - **Conditional edge:** If the last message has tool_calls → go to tools node. Otherwise → END.
  - The loop continues until the LLM produces a response without tool calls.

### Q3.3: "What is LangGraph and how does it differ from LangChain?"

**Answer:**
- **LangChain:** A framework for building LLM applications with chains (sequential pipelines), tools, and memory. Great for linear workflows.
- **LangGraph:** Built on top of LangChain, adds **stateful, cyclic graphs** for agent orchestration. The key difference is the ability to create **loops** (ReAct cycles) and **conditional routing** — which LangChain chains can't do natively.
- LangGraph uses:
  - **StateGraph:** A directed graph with typed state that persists across node executions.
  - **Nodes:** Functions that read/modify state.
  - **Edges:** Transitions between nodes (can be conditional).
  - **Reducers:** How state updates are combined (e.g., `add_messages` appends to the message list).
- **Project reference:** See `build_agent()` in `app/agents/graph.py`.

### Q3.4: "How do you handle tool errors in the agent loop?"

**Answer:**
- LangGraph's `ToolNode` catches exceptions from tool execution and returns them as ToolMessage content with an error description.
- The LLM then sees the error and can decide to retry with different parameters or give a fallback answer.
- This is inherent to the ReAct pattern — the agent can "observe" failures and adapt.
- Additionally, our `safe_math.py` returns error strings (not exceptions) for invalid expressions, so the agent always gets a usable response.

### Q3.5: "What is tool calling and how does it work under the hood?"

**Answer:**
- When you `.bind_tools(tools)` on a ChatOpenAI model, LangChain sends the tools' JSON schemas (name, description, parameter types) to the OpenAI API as `functions`/`tools` in the request.
- The LLM's response can contain `tool_calls` — structured JSON objects specifying which function to call and with what arguments.
- LangGraph's ToolNode matches the function name, deserializes the arguments, calls the Python function, and wraps the return value in a ToolMessage.
- This ToolMessage is then appended to the conversation and sent back to the LLM for further reasoning.

---

## 4. LLM Fundamentals

### Q4.1: "What is temperature and why did you set it to 0.0?"

**Answer:**
- Temperature controls the randomness of LLM output. Higher = more creative/diverse, lower = more deterministic/focused.
- Temperature 0.0 = the model always picks the most likely token. Ideal for RAG where we want factual, consistent answers.
- For creative tasks (brainstorming, writing), you'd use 0.7-1.0.
- **Project reference:** Configured in `app/core/config.py` as `llm_temperature`.

### Q4.2: "Explain the difference between text-embedding-3-small and text-embedding-3-large."

**Answer:**
- Both are OpenAI's latest embedding models. The key differences:
  - **small:** 1536 dimensions, cheaper ($0.02/1M tokens), faster. Good for most use cases.
  - **large:** 3072 dimensions, more expensive, higher accuracy on benchmarks.
- Our project uses `text-embedding-3-small` as the default (configurable via env var).
- The dimension count affects storage (pgvector index size) and search speed.

### Q4.3: "What are tokens and why do they matter?"

**Answer:**
- Tokens are the basic units that LLMs process — roughly 4 characters or 0.75 words each.
- They matter because: LLMs have **context window limits** (e.g., 128K tokens for GPT-4o), API pricing is per-token, and token count affects latency.
- In RAG, we need to fit the system prompt + retrieved context + user query + the answer within the context window, which is why we chunk documents.

### Q4.4: "What is hallucination and how does your system mitigate it?"

**Answer:**
- Hallucination = the LLM generating plausible-sounding but factually incorrect information.
- Our mitigations:
  1. **RAG grounding:** The agent MUST call `knowledge_base_search` before answering factual questions.
  2. **System prompt rules:** "Never fabricate. If the context doesn't contain the answer, say so."
  3. **Citation markers:** [doc:id] tags force the model to reference specific sources.
  4. **Faithfulness evaluation:** Our eval pipeline measures how well the answer is grounded in context.
  5. **Temperature 0.0:** Minimizes creative/unpredictable outputs.

---

## 5. Vector Databases & Embeddings

### Q5.1: "Why pgvector instead of Pinecone/Weaviate/Chroma?"

**Answer:**
- **pgvector** is a PostgreSQL extension, meaning:
  - Uses existing PostgreSQL infrastructure (most companies already have Postgres).
  - No separate service to manage — vectors live alongside your relational data.
  - Full SQL capabilities for metadata filtering.
  - ACID transactions for consistency.
  - Open source and self-hostable.
- Trade-off: Purpose-built vector DBs (Pinecone, Weaviate) may have better performance at very large scale (billions of vectors), but pgvector is excellent for most production workloads.

### Q5.2: "What is cosine similarity and how does it work for retrieval?"

**Answer:**
- Cosine similarity measures the angle between two vectors, ignoring magnitude.
- Formula: `cos(θ) = (A · B) / (|A| × |B|)`, result ranges from -1 to 1.
- Two similar texts → similar embedding vectors → small angle → high cosine similarity (close to 1.0).
- In pgvector, this is implemented as a distance operator (`<=>` for cosine distance) with optional HNSW or IVFFlat indexes for fast approximate search.

### Q5.3: "What indexing strategies does pgvector support?"

**Answer:**
- **Flat (exact):** Brute-force comparison against all vectors. Exact results but O(n) scan.
- **IVFFlat:** Inverted File Index — clusters vectors into lists, only searches nearby clusters. Faster but approximate.
- **HNSW:** Hierarchical Navigable Small World — graph-based index. Best balance of speed and accuracy for most workloads. Recommended for production.

---

## 6. Evaluation & Quality Metrics

### Q6.1: "What is RAGAS and what metrics does it define?"

**Answer:**
- RAGAS (Retrieval Augmented Generation Assessment) is a framework for evaluating RAG pipelines.
- It defines four core metrics:
  1. **Faithfulness:** Is the answer grounded in the retrieved context?
  2. **Answer Relevancy:** Does the answer address the question?
  3. **Context Precision:** Are the retrieved contexts relevant?
  4. **Context Recall:** Does the context cover the ground-truth answer?
- Our project implements these from first principles using LLM-as-judge, not the black-box ragas library.
- **Project reference:** See `app/evaluation/metrics.py`.

### Q6.2: "What is LLM-as-Judge? What are its limitations?"

**Answer:**
- Instead of human evaluation (slow, expensive), we use ANOTHER LLM to judge the quality of outputs.
- The judge LLM reads the question, context, and answer, then scores on specific criteria.
- **Limitations:**
  - **Self-bias:** If the same model generates and judges, it may rate its own outputs favorably.
  - **Position bias:** LLMs may score content differently based on its position in the prompt.
  - **Inconsistency:** Even at temperature=0, judge scores can vary slightly across runs.
  - **Cost:** Each evaluation requires additional LLM API calls.
- **Mitigations:** Use temperature=0, structured JSON output, clear scoring rubrics, and ideally a stronger model as judge than the one being evaluated.

### Q6.3: "How do you close the evaluation loop in production?"

**Answer:**
- Three feedback signals feed back into trace quality:
  1. **Offline eval:** The eval harness (`scripts/run_eval.py`) computes RAGAS metrics and attaches scores to Langfuse traces.
  2. **User feedback:** The `/feedback` endpoint lets users submit thumbs up/down, attached to the same trace.
  3. **Langfuse datasets:** Test sets are pushed to Langfuse for repeatable experiment runs across different configs.
- This creates a **closed loop**: you can measure quality, change something (model, prompt, retrieval params), re-run eval, and compare.
- **Project reference:** `app/evaluation/evaluate.py` and `app/api/main.py` (feedback endpoint).

---

## 7. Observability & Production Readiness

### Q7.1: "What is Langfuse and why is it important for LLM applications?"

**Answer:**
- Langfuse is an open-source LLM observability platform (like Datadog but for AI apps).
- It provides: **traces** (end-to-end request tracking), **spans** (sub-steps), **scores** (quality metrics + user feedback), **sessions** (conversation grouping), and **datasets** (eval experiments).
- Why important: LLM applications are non-deterministic — you can't just look at logs. You need to trace the full reasoning chain, see what context was retrieved, what the model decided, and whether the user was satisfied.
- **Project reference:** All observability code is in `app/observability/langfuse_client.py`.

### Q7.2: "How does your system trace a request end-to-end?"

**Answer:**
- Every `/chat` request creates a Langfuse trace via the LangChain CallbackHandler.
- The trace captures:
  - LLM calls (input tokens, output tokens, model used)
  - Tool calls (which tool, arguments, results)
  - Graph node transitions (agent → tools → agent → ...)
  - Custom spans (e.g., `hybrid_retrieve` records vector/BM25/fused counts)
- Session ID and user ID are propagated for conversation grouping.
- Eval scores and user feedback are attached to the trace as scores.

### Q7.3: "What happens when Langfuse is down or not configured?"

**Answer:**
- **Graceful degradation:** The entire tracing layer becomes a no-op.
- `get_langfuse()` returns None → all functions check for None and skip.
- `trace_span()` yields None → the `with` block runs normally without tracing.
- `get_callback_handler()` returns None → the agent runs without callbacks.
- This means: local development and tests work without any external services.
- **Project reference:** The conditional import + None checks in `app/observability/langfuse_client.py`.

---

## 8. Prompt Engineering

### Q8.1: "How did you design the system prompt and why those specific rules?"

**Answer:**
- The system prompt in `app/agents/prompts.py` has five rules, each addressing a real problem:
  1. **Must call knowledge_base_search:** Prevents the LLM from answering from training data (could be outdated).
  2. **Use calculator for math:** LLMs are notoriously bad at arithmetic. Delegating to a tool ensures correctness.
  3. **Web search as last resort:** Prioritizes internal knowledge over external, reducing latency and cost.
  4. **Cite sources with [doc:id]:** Makes answers verifiable and traceable.
  5. **Never fabricate:** The most important anti-hallucination guardrail.
- The prompt ends with "Prefer 'I don't have that information' over guessing" — better to admit ignorance than hallucinate.

### Q8.2: "What is the difference between a system prompt and a user prompt?"

**Answer:**
- **System prompt (SystemMessage):** Sets the AI's behavior, personality, and rules. Persistent across the conversation. The user doesn't see it.
- **User prompt (HumanMessage):** The actual question or instruction from the user.
- In our system, the system prompt is always the first message in the conversation, followed by the user's query as a HumanMessage.

---

## 9. System Design & Architecture

### Q9.1: "Design a RAG system that handles 10,000 queries per minute."

**Answer framework:**
- **Retrieval layer:** pgvector with HNSW index for fast ANN search. Read replicas for horizontal scaling. Redis semantic cache for repeated queries.
- **Embedding layer:** Batch embed queries. Use a GPU-accelerated embedding service (or OpenAI's batch API).
- **LLM layer:** Use a load balancer across multiple LLM API endpoints. Consider smaller models (GPT-4o-mini) for lower latency. Implement streaming for perceived speed.
- **Caching:** Semantic cache (embed query → check if a similar query was recently answered). Dramatically reduces LLM calls.
- **Infrastructure:** Kubernetes for auto-scaling. Message queue (SQS/RabbitMQ) for async processing. CDN for static assets.
- **Monitoring:** Langfuse for LLM-specific observability. Prometheus + Grafana for infrastructure metrics. Alerts on latency p99, error rate, and eval score drops.

### Q9.2: "How would you add multi-tenant support to this system?"

**Answer:**
- **Namespace per tenant:** Each tenant gets a separate pgvector collection (or filtered by tenant_id metadata).
- **API key authentication:** Each tenant gets their own API key; middleware maps key → tenant_id.
- **Data isolation:** Retrieval queries filter by tenant_id to prevent data leakage.
- **Rate limiting:** Per-tenant rate limits to prevent one tenant from consuming all resources.
- **Configurable models:** Allow tenants to choose their own LLM model (some may want GPT-4o for accuracy, others GPT-4o-mini for cost).

### Q9.3: "How would you deploy this system to production?"

**Answer:**
- **Containerization:** Docker (already have docker-compose.yml). Multi-stage build for smaller images.
- **Orchestration:** Kubernetes with HPA (Horizontal Pod Autoscaler) based on CPU/request count.
- **Database:** Managed PostgreSQL (AWS RDS, GCP Cloud SQL) with pgvector extension. Connection pooling via PgBouncer.
- **Secrets management:** Vault or AWS Secrets Manager for API keys (not .env files in production).
- **CI/CD:** GitHub Actions → run tests → build image → deploy to staging → run eval suite → promote to production.
- **Monitoring:** Langfuse + Prometheus + Grafana + PagerDuty alerting.

---

## 10. Python & Software Engineering

### Q10.1: "Explain the @lru_cache pattern used throughout the project."

**Answer:**
- `@lru_cache` is Python's built-in memoization decorator. It caches the return value of a function based on its arguments.
- In our project, it's used on functions with **no arguments** (like `get_settings()`, `get_embeddings()`, `build_agent()`) to implement the **singleton pattern** — the object is created once and reused everywhere.
- Benefits: Avoids repeated initialization (parsing env vars, loading models, compiling graphs), ensures consistent state across the app.
- **Project reference:** Used in `config.py`, `embeddings.py`, `vector_store.py`, `graph.py`.

### Q10.2: "Why use Pydantic models instead of plain dictionaries?"

**Answer:**
- **Type safety:** Pydantic validates data at construction time. A missing required field raises an error immediately, not at runtime.
- **IDE support:** Auto-completion, type checking, and documentation.
- **Serialization:** Automatic JSON serialization/deserialization for API requests/responses.
- **API docs:** FastAPI uses Pydantic schemas to auto-generate Swagger/OpenAPI documentation.
- **Project reference:** All data models in `app/core/schemas.py`.

### Q10.3: "How do you handle security in the calculator tool?"

**Answer:**
- The calculator uses **AST (Abstract Syntax Tree) parsing** instead of Python's `eval()`.
- `eval()` can execute arbitrary Python code — `eval("__import__('os').system('rm -rf /')")` would destroy the system.
- Our safe evaluator only allows: numeric constants, binary operators (+, -, *, /, **, %, //), and unary negation.
- Any other AST node (function calls, imports, attribute access) raises a ValueError.
- This is an **allowlist** approach — explicitly listing what IS safe, rather than trying to block what ISN'T.
- **Project reference:** `app/agents/safe_math.py`.

### Q10.4: "What testing strategy did you use?"

**Answer:**
- **Pure logic separation:** Deterministic components (`fusion.py`, `safe_math.py`) are separated from I/O-heavy components, enabling fast unit tests without external services.
- **Unit tests:** Test min-max normalization, hybrid fusion deduplication, and safe math (including security tests for code injection).
- **No mocking needed:** By testing pure functions, we avoid the brittleness of mocked tests.
- **Project reference:** `tests/test_core.py`.

---

## 11. Consulting & PwC-Specific Questions

### Q11.1: "How would you explain RAG to a non-technical client?"

**Answer:**
- "Think of the AI as a very smart intern. Without RAG, the intern answers from general knowledge — which might be outdated or wrong. With RAG, the intern first searches your company's document library, reads the relevant pages, and then answers based on those specific documents. They even cite which documents they used, so you can verify."

### Q11.2: "A client wants to build a chatbot over their internal documents. How would you approach it?"

**Answer framework:**
1. **Discovery:** What documents? What format? How much data? What questions will users ask? What's the accuracy requirement?
2. **Data pipeline:** Document loading → chunking → embedding → indexing. Handle PDFs, Word docs, structured data.
3. **Retrieval strategy:** Start with hybrid (vector + keyword). Add metadata filtering if documents have categories/departments.
4. **Evaluation:** Define success metrics with the client. Set up an eval dataset. Run before launch AND continuously in production.
5. **Observability:** Implement Langfuse tracing so the client can see what the AI is doing and catch issues early.
6. **Iteration:** Launch MVP → collect user feedback → improve retrieval/prompts → measure improvement → iterate.

### Q11.3: "What are the risks of deploying GenAI in an enterprise setting?"

**Answer:**
- **Hallucination:** AI generates confident but wrong answers. Mitigate with RAG + evaluation + citation.
- **Data privacy:** Sending sensitive documents to external APIs (OpenAI). Mitigate with self-hosted models or enterprise API agreements.
- **Compliance:** Generated content may not meet regulatory requirements. Add human-in-the-loop for critical decisions.
- **Cost:** LLM API costs can escalate quickly. Monitor per-query costs, implement caching, use smaller models where possible.
- **Bias:** LLMs can produce biased outputs. Implement content moderation and output guardrails.
- **Dependency risk:** Over-reliance on a single LLM provider. Design for provider abstraction.

### Q11.4: "How would you measure ROI of a GenAI solution for a client?"

**Answer:**
- **Time saved:** How many hours of manual work (research, writing, data lookup) does the system automate?
- **Accuracy improvement:** Compare AI-assisted accuracy vs. manual accuracy on a benchmark.
- **User satisfaction:** NPS/CSAT scores, user feedback from the `/feedback` endpoint.
- **Query resolution rate:** What percentage of questions does the system answer correctly without human escalation?
- **Cost per query:** Total infrastructure + API costs divided by number of queries served.

---

## 12. Behavioral / Situational Questions

### Q12.1: "Tell me about a time you had to learn a new technology quickly."

**Framework:** Use the STAR method (Situation, Task, Action, Result).
- Connect to learning LangGraph, Langfuse, or hybrid retrieval for this project.
- Emphasize: reading documentation, building a proof of concept, iterating based on results.

### Q12.2: "How do you stay current with the rapidly evolving GenAI landscape?"

**Answer:**
- Follow key research (arXiv papers on RAG, agents, evaluation).
- Hands-on experimentation (this project is evidence of that).
- Community engagement (LangChain Discord, Hugging Face forums, AI Twitter/X).
- Attend PwC's internal AI knowledge sharing sessions (show interest in their culture).

### Q12.3: "Describe a situation where you disagreed with a technical decision."

**Framework:**
- State the disagreement objectively.
- Explain your reasoning with evidence (benchmarks, documentation, first principles).
- Show willingness to compromise or run an experiment to settle the debate.
- Emphasize: "I'd rather be right than win the argument."

### Q12.4: "Why PwC? Why this role?"

**Answer framework:**
- PwC's Advisory practice is at the intersection of technology and business impact — you get to build AI systems that solve real client problems, not just research prototypes.
- The GenAI/Agentic AI focus aligns with your skills (this project demonstrates exactly that).
- The GCC (Global Capability Center) in Bangalore is PwC's tech hub, meaning you'll work on cutting-edge projects with global exposure.
- You're excited about the consulting model: deep technical work + client-facing impact.

---

## Quick Reference: Key Project Stats

| Metric | Value |
|--------|-------|
| Total Python modules | 20 (including `__init__.py` files) |
| Retrieval strategy | Hybrid (pgvector dense + BM25 sparse + min-max fusion + cross-encoder rerank) |
| Agent framework | LangGraph (StateGraph with ReAct loop) |
| Tools available | 3 (knowledge_base_search, calculator, web_search) |
| Evaluation metrics | 4 (faithfulness, answer_relevancy, context_precision, context_recall) |
| Observability | Langfuse (traces, spans, scores, sessions, datasets) |
| API framework | FastAPI (3 endpoints: /chat, /feedback, /health) |
| Vector database | pgvector (PostgreSQL extension) |
| Embedding model | text-embedding-3-small (OpenAI) |
| LLM model | gpt-4o-mini (configurable) |
| Reranker model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Test coverage | Unit tests for pure-logic components (fusion, safe math) |

---

## Technologies to Review Before the Interview

- **Python:** Pydantic, FastAPI, async/await, decorators (`@lru_cache`, `@tool`), type hints
- **LangChain/LangGraph:** Chains, tools, callbacks, StateGraph, conditional edges, ToolNode
- **Vector Databases:** pgvector, embeddings, cosine similarity, ANN indexes (HNSW, IVFFlat)
- **Search:** BM25 algorithm, TF-IDF, hybrid retrieval, cross-encoder reranking
- **LLM Concepts:** Tokens, context windows, temperature, tool calling, structured output
- **Evaluation:** RAGAS metrics, LLM-as-judge, faithfulness, relevancy, precision, recall
- **Observability:** Langfuse, traces/spans/scores, LangChain callbacks
- **Infrastructure:** Docker, PostgreSQL, REST APIs, environment variables, CI/CD

---

*Good luck with the interview! The fact that you built this project end-to-end already puts you ahead of most candidates.*
