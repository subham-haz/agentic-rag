# Agentic RAG with Langfuse Observability

A production-grade reference implementation showcasing four pillars: **Agents**
(LangGraph), **RAG** (hybrid retrieval + reranking), **Evaluation** (RAGAS-style
LLM-as-judge), and **Observability** (Langfuse tracing, scores, and datasets).

## Architecture

```
                ┌─────────────┐      ┌──────────────────────────────┐
   POST /chat ─▶│ FastAPI      │─────▶│ LangGraph Agent (ReAct loop) │
                └─────────────┘      └──────────────┬───────────────┘
                                                    │ tool calls
                            ┌───────────────────────┼───────────────────┐
                            ▼                       ▼                   ▼
                  knowledge_base_search        calculator          web_search
                            │
                            ▼
              ┌──────────────────────────────┐
              │ Hybrid Retriever             │
              │  pgvector (dense)            │
              │  + BM25 (sparse)             │
              │  → min-max fusion (alpha)    │
              │  → cross-encoder rerank      │
              └──────────────────────────────┘

   Every LLM call, tool call, graph node, and retrieval span is traced to
   Langfuse. Eval metrics and user feedback are attached to traces as scores.
```

## Components

| Layer          | Module                          | What it does                                            |
|----------------|---------------------------------|---------------------------------------------------------|
| Config         | `app/core/config.py`            | Typed settings via pydantic-settings                    |
| Schemas        | `app/core/schemas.py`           | Shared Pydantic models                                  |
| Observability  | `app/observability/`            | Langfuse client, spans, scores, callback handler        |
| RAG            | `app/rag/`                      | Chunking, pgvector, BM25, fusion, cross-encoder rerank  |
| Agents         | `app/agents/`                   | LangGraph graph, tools, safe calculator, prompts        |
| Evaluation     | `app/evaluation/`               | LLM-as-judge metrics + Langfuse dataset runs            |
| API            | `app/api/main.py`               | `/chat`, `/feedback`, `/health`                         |

## Quickstart

```bash
cp .env.example .env          # add your OpenAI + Langfuse keys
docker compose up -d db       # postgres + pgvector
pip install -r requirements.txt

python scripts/ingest.py --path data       # chunk + index
uvicorn app.api.main:app --reload          # serve

curl -X POST localhost:8000/chat \
  -H 'content-type: application/json' \
  -d '{"query":"What retrieval strategy does this system use?","session_id":"demo"}'
```

## Evaluation

```bash
python scripts/run_eval.py
```

Runs the agent over a dataset, computes faithfulness / answer-relevancy /
context-precision / context-recall, prints aggregates, and attaches each score
to its Langfuse trace. Also pushes the dataset to Langfuse for repeatable runs.

## Observability highlights (interview talking points)

- **End-to-end traces**: one trace per request spanning the agent loop, each tool
  call, and the retrieval step — with vector/BM25/fused counts recorded as span
  metadata.
- **Sessions & users**: `session_id` / `user_id` propagate so traces group into
  conversations.
- **Closed loop**: `/feedback` attaches user thumbs up/down to the trace; the eval
  harness attaches metric scores to the same trace id, so production quality is
  measurable, not guessed.
- **Graceful degradation**: with no Langfuse keys the whole tracing layer no-ops,
  so local dev and tests need zero external services.

## Design decisions worth defending

- **Hybrid > pure vector**: BM25 catches exact-term/rare-token queries that dense
  retrieval misses; fusion + rerank gives the best of both.
- **LLM-as-judge metrics from first principles** (not just `ragas` black-box) so
  the scoring logic is transparent and tunable.
- **Pure logic split out** (`fusion.py`, `safe_math.py`) so deterministic units
  are testable without spinning up a database or model.

## Tests

```bash
pytest tests/ -v
```
