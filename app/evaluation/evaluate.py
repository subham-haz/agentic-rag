"""
Offline Evaluation Harness
============================

Provides the end-to-end evaluation pipeline that:
    1. Runs the agent over a test dataset (set of question-answer pairs)
    2. Computes RAGAS-style quality metrics for each question
    3. Attaches metric scores to Langfuse traces (connecting eval to production)
    4. Prints an aggregate report with average scores per metric
    5. Optionally pushes the dataset to Langfuse for repeatable experiment runs

Why offline evaluation matters:
    - Measures RAG quality BEFORE deploying to production
    - Detects regressions when you change retrieval parameters or prompts
    - Provides quantitative evidence of system quality for stakeholders
    - Closes the eval loop: production traces get quality scores attached

The evaluation loop architecture:

    For each test question:
        ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
        │ Run the  │────▶│ Retrieve │────▶│ Compute  │────▶│ Attach   │
        │  Agent   │     │ Contexts │     │ Metrics  │     │ Scores   │
        └──────────┘     └──────────┘     └──────────┘     │to Langfuse│
                                                           └──────────┘

Usage:
    from app.evaluation.evaluate import run_evaluation
    dataset = [
        {"question": "What is hybrid retrieval?", "ground_truth": "A combination of..."},
    ]
    aggregate = run_evaluation(dataset)
    # {"faithfulness": 0.95, "answer_relevancy": 0.88, ...}
"""

from __future__ import annotations

import statistics
from collections import defaultdict

from app.agents.graph import run_agent
from app.core.logging_config import get_logger
from app.core.schemas import EvalResult, EvalSample
from app.evaluation.metrics import evaluate_sample
from app.observability.langfuse_client import flush, get_langfuse, score_trace

logger = get_logger(__name__)


def _retrieve_contexts(query: str) -> list[str]:
    """
    Retrieve document contexts for a given query (used for evaluation metrics).

    Calls the hybrid retrieval pipeline to get the same contexts that the agent
    would have access to, then extracts just the text content.

    Note: This import is deferred to avoid circular imports at module load time.

    Args:
        query: The evaluation question to retrieve contexts for.

    Returns:
        list[str]: The text content of retrieved document chunks.
    """
    from app.rag.retriever import hybrid_retrieve
    return [c.content for c in hybrid_retrieve(query)]


def run_evaluation(dataset: list[dict]) -> dict[str, float]:
    """
    Run the full evaluation pipeline over a test dataset.

    For each question in the dataset:
        1. Run the agent to get an answer
        2. Retrieve contexts for metric computation
        3. Compute all RAGAS-style metrics (faithfulness, relevancy, precision, recall)
        4. Attach metric scores to the Langfuse trace (if available)
        5. Log per-question results

    After all questions are processed, compute and return aggregate (mean) scores.

    Args:
        dataset: A list of test cases, each a dict with:
                 - "question" (str, required): The test question
                 - "ground_truth" (str, optional): The expected correct answer

    Returns:
        dict[str, float]: Aggregate scores per metric, e.g.:
                         {"faithfulness": 0.95, "answer_relevancy": 0.88, ...}
    """
    # Collect scores per metric across all questions for averaging
    per_metric: dict[str, list[float]] = defaultdict(list)

    for row in dataset:
        question = row["question"]
        ground_truth = row.get("ground_truth")

        # Step 1: Run the agent to get an answer (just like a real user query)
        response = run_agent(question, session_id="eval")

        # Step 2: Retrieve contexts (for context precision/recall metrics)
        contexts = _retrieve_contexts(question)

        # Step 3: Build an EvalSample and compute all metrics
        sample = EvalSample(
            question=question,
            ground_truth=ground_truth,
            contexts=contexts,
            answer=response.answer,
        )
        results: list[EvalResult] = evaluate_sample(sample)

        # Step 4: Record results and attach scores to Langfuse traces
        for r in results:
            per_metric[r.metric].append(r.score)

            # Attach metric score to the Langfuse trace for this question
            # This connects eval metrics to the actual agent execution trace
            if response.trace_id:
                score_trace(response.trace_id, r.metric, r.score, r.detail.get("reason"))

        # Log per-question results for monitoring progress
        logger.info(
            "Q: %s | %s",
            question[:60],
            ", ".join(f"{r.metric}={r.score:.2f}" for r in results),
        )

    # Compute aggregate (mean) scores across all questions
    aggregate = {m: round(statistics.mean(v), 3) for m, v in per_metric.items() if v}
    logger.info("Aggregate: %s", aggregate)

    # Flush any pending Langfuse events to ensure scores are persisted
    flush()

    return aggregate


def push_dataset_to_langfuse(name: str, dataset: list[dict]) -> None:
    """
    Create a named dataset in Langfuse for repeatable experiment runs.

    Langfuse datasets allow you to:
        - Run the same test set multiple times with different configurations
        - Track quality improvements/regressions over time
        - Compare experiment runs side-by-side in the Langfuse dashboard

    Args:
        name:    The name for the Langfuse dataset (e.g., "agentic-rag-eval").
        dataset: A list of test cases to push, each with "question" and optional "ground_truth".
    """
    client = get_langfuse()

    # Skip if Langfuse is not configured
    if client is None:
        logger.warning("Langfuse not configured; skipping dataset push.")
        return

    # Create the dataset (or update if it already exists)
    client.create_dataset(name=name)

    # Add each test case as a dataset item
    for row in dataset:
        client.create_dataset_item(
            dataset_name=name,
            input={"question": row["question"]},
            expected_output=row.get("ground_truth"),
        )

    logger.info("Pushed %d items to Langfuse dataset '%s'.", len(dataset), name)
