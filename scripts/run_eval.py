"""
Evaluation Runner Script
==========================

This script runs the offline evaluation suite to measure the RAG system's quality.
It tests the system with a predefined set of question-answer pairs and computes
RAGAS-style metrics.

What this script does:
    1. Pushes the test dataset to Langfuse (for repeatable experiment tracking)
    2. For each test question:
       a. Runs the agent to get an answer
       b. Retrieves contexts for metric computation
       c. Computes 4 quality metrics using LLM-as-judge
       d. Attaches scores to the Langfuse trace
    3. Prints aggregate (average) scores across all questions

The sample dataset includes three types of questions:
    - Retrieval question: Tests if the system can find and use internal documents
    - Observability question: Tests knowledge about the system's own architecture
    - Math question: Tests the calculator tool integration

Usage:
    python scripts/run_eval.py

    Expected output (example):
    {
      "faithfulness": 0.95,
      "answer_relevancy": 0.90,
      "context_precision": 0.87,
      "context_recall": 0.82
    }

Prerequisites:
    - The agent must be operational (pgvector running, OpenAI key set)
    - Documents must be ingested first (run scripts/ingest.py)
"""

from __future__ import annotations

import json

from app.core.logging_config import configure_logging, get_logger
from app.evaluation.evaluate import push_dataset_to_langfuse, run_evaluation

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Sample Evaluation Dataset
# ---------------------------------------------------------------------------
# Each entry contains a "question" and a "ground_truth" (expected answer).
# The ground_truth is used to compute context_recall (does the retrieved
# context contain the information needed for the correct answer?).
#
# In a real project, this dataset would be much larger and loaded from a
# file or database. It should cover diverse question types and edge cases.
# ---------------------------------------------------------------------------
SAMPLE_DATASET = [
    {
        # Tests retrieval: Can the system find docs about its own retrieval strategy?
        "question": "What retrieval strategy does this system use?",
        "ground_truth": "A hybrid of dense pgvector search and sparse BM25, fused and reranked with a cross-encoder.",
    },
    {
        # Tests retrieval: Can the system find docs about its observability setup?
        "question": "How is observability implemented?",
        "ground_truth": "Through Langfuse tracing across retrieval, the agent graph, and evaluation scores.",
    },
    {
        # Tests the calculator tool: Can the agent use the calculator correctly?
        "question": "What is 145 multiplied by 12?",
        "ground_truth": "1740",
    },
]


def main() -> None:
    """
    Main entry point for the evaluation script.

    Steps:
        1. Configure logging
        2. Push the test dataset to Langfuse (for experiment tracking)
        3. Run the evaluation pipeline over all test questions
        4. Print the aggregate scores as formatted JSON
    """
    # Initialize structured logging
    configure_logging()

    # Push the dataset to Langfuse for repeatable experiment runs
    # This allows you to re-run the same test set with different configs
    push_dataset_to_langfuse("agentic-rag-eval", SAMPLE_DATASET)

    # Run the full evaluation and get aggregate metric scores
    aggregate = run_evaluation(SAMPLE_DATASET)

    # Pretty-print the results
    print(json.dumps(aggregate, indent=2))


# Standard Python idiom: only run main() when this script is executed directly
if __name__ == "__main__":
    main()
