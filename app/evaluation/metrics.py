"""
RAG Evaluation Metrics (LLM-as-Judge)
=======================================

Implements RAGAS-style evaluation metrics from first principles, so the logic
is fully transparent and explainable in interviews (not a black-box library).

What is LLM-as-Judge?
    Instead of manual human evaluation (slow, expensive), we use ANOTHER LLM
    to judge the quality of our RAG system's outputs. The judge LLM reads the
    question, context, and answer, then scores them on specific criteria.

The four core metrics (each returns 0.0 to 1.0):

    1. FAITHFULNESS — Is the answer grounded in the retrieved context?
       Score 1.0 = every claim in the answer is supported by the context
       Score 0.0 = the answer contains hallucinated/unsupported claims

    2. ANSWER RELEVANCY — Does the answer address the user's question?
       Score 1.0 = the answer directly and completely answers the question
       Score 0.0 = the answer is off-topic or doesn't address the question

    3. CONTEXT PRECISION — Are the retrieved chunks actually relevant?
       Score 1.0 = all retrieved chunks are relevant to the question
       Score 0.0 = none of the retrieved chunks are relevant (retrieval failed)

    4. CONTEXT RECALL — Does the context cover the ground-truth answer?
       Score 1.0 = the context contains all info needed for the correct answer
       Score 0.0 = the context is missing key information

Why build from first principles instead of using the `ragas` library?
    - Full transparency: you can read and explain every prompt
    - Customizable: easy to tweak scoring criteria for your domain
    - Interview-defensible: you understand the internals, not just the API
    - The official ragas package is also supported (see evaluate.py)
"""

from __future__ import annotations

import json
from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.core.config import get_settings
from app.core.schemas import EvalResult, EvalSample


@lru_cache
def _judge() -> ChatOpenAI:
    """
    Create and cache the LLM used as the evaluation judge.

    Uses temperature=0.0 for deterministic, consistent scoring.
    The judge LLM should ideally be the same or stronger model than
    the one being evaluated to ensure reliable judgments.

    Returns:
        ChatOpenAI: A deterministic LLM client for evaluation scoring.
    """
    settings = get_settings()
    return ChatOpenAI(
        model=settings.llm_model,       # Same model as the agent (configurable)
        temperature=0.0,                 # Deterministic for reproducible scores
        api_key=settings.openai_api_key,
    )


def _ask_score(prompt: str) -> tuple[float, str]:
    """
    Ask the judge LLM to score something and return a (score, reason) tuple.

    The judge is prompted to return JSON like:
        {"score": 0.85, "reason": "The answer is mostly grounded but one claim..."}

    This function handles:
        - Sending the prompt to the judge LLM
        - Stripping markdown formatting (```json blocks) from the response
        - Parsing the JSON response
        - Returning (0.0, error_message) if parsing fails

    Args:
        prompt: The evaluation prompt asking the judge to score something.

    Returns:
        tuple[float, str]: A (score, reason) tuple where score is 0.0-1.0
                          and reason explains the judgment.
    """
    # Get the judge's response
    raw = _judge().invoke(prompt).content
    text = str(raw).strip()

    # Strip common markdown code block wrappers that LLMs often add
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```")

    try:
        # Parse the JSON response
        data = json.loads(text)
        return float(data.get("score", 0.0)), str(data.get("reason", ""))
    except Exception:
        # If JSON parsing fails, return 0.0 with the raw output for debugging
        return 0.0, f"unparseable judge output: {text[:120]}"


def faithfulness(sample: EvalSample) -> EvalResult:
    """
    Evaluate FAITHFULNESS: Is every claim in the answer supported by the context?

    A high faithfulness score means the answer is well-grounded and doesn't
    contain hallucinated information. This is the most important metric for
    preventing AI hallucination.

    Args:
        sample: An evaluation sample containing the answer and retrieved contexts.

    Returns:
        EvalResult: The faithfulness score (0.0 = hallucinated, 1.0 = fully grounded).
    """
    # Join all retrieved context chunks into a single string
    context = "\n".join(sample.contexts)

    # Ask the judge to evaluate if every claim in the answer is supported
    prompt = (
        "You are evaluating FAITHFULNESS: whether every claim in the ANSWER is "
        "supported by the CONTEXT. Return JSON {\"score\": 0..1, \"reason\": str}. "
        "1.0 = fully grounded, 0.0 = hallucinated.\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{sample.answer}"
    )
    score, reason = _ask_score(prompt)
    return EvalResult(metric="faithfulness", score=score, detail={"reason": reason})


def answer_relevancy(sample: EvalSample) -> EvalResult:
    """
    Evaluate ANSWER RELEVANCY: Does the answer directly address the question?

    A high relevancy score means the answer is on-topic and useful.
    Low scores indicate the answer went off-topic or addressed a different question.

    Args:
        sample: An evaluation sample containing the question and the generated answer.

    Returns:
        EvalResult: The relevancy score (0.0 = off-topic, 1.0 = directly addresses question).
    """
    prompt = (
        "You are evaluating ANSWER RELEVANCY: whether the ANSWER directly addresses "
        "the QUESTION. Return JSON {\"score\": 0..1, \"reason\": str}.\n\n"
        f"QUESTION:\n{sample.question}\n\nANSWER:\n{sample.answer}"
    )
    score, reason = _ask_score(prompt)
    return EvalResult(metric="answer_relevancy", score=score, detail={"reason": reason})


def context_precision(sample: EvalSample) -> EvalResult:
    """
    Evaluate CONTEXT PRECISION: Are the retrieved context chunks relevant to the question?

    High precision means the retrieval pipeline is fetching useful documents.
    Low precision means the retrieval is returning irrelevant noise, which wastes
    the LLM's context window and can lead to worse answers.

    Args:
        sample: An evaluation sample containing the question and retrieved context chunks.

    Returns:
        EvalResult: The precision score (0.0 = all irrelevant, 1.0 = all relevant).
    """
    # Separate chunks with "---" dividers for clarity
    context = "\n---\n".join(sample.contexts)

    prompt = (
        "You are evaluating CONTEXT PRECISION: what fraction of the retrieved "
        "CONTEXT chunks are relevant to answering the QUESTION. Return JSON "
        "{\"score\": 0..1, \"reason\": str}.\n\n"
        f"QUESTION:\n{sample.question}\n\nCONTEXT CHUNKS:\n{context}"
    )
    score, reason = _ask_score(prompt)
    return EvalResult(metric="context_precision", score=score, detail={"reason": reason})


def context_recall(sample: EvalSample) -> EvalResult:
    """
    Evaluate CONTEXT RECALL: Does the retrieved context cover the ground-truth answer?

    High recall means the retrieval pipeline found all the information needed
    to produce the correct answer. Low recall means important information was missed.

    Requires a ground_truth answer to compare against. If no ground truth is
    provided, returns 0.0 with an explanation.

    Args:
        sample: An evaluation sample containing the ground truth answer and
                retrieved context chunks.

    Returns:
        EvalResult: The recall score (0.0 = missing info, 1.0 = full coverage).
    """
    # Can't evaluate recall without a ground truth answer to compare against
    if not sample.ground_truth:
        return EvalResult(
            metric="context_recall", score=0.0, detail={"reason": "no ground_truth"}
        )

    context = "\n".join(sample.contexts)

    prompt = (
        "You are evaluating CONTEXT RECALL: whether the CONTEXT contains the "
        "information present in the GROUND TRUTH answer. Return JSON "
        "{\"score\": 0..1, \"reason\": str}.\n\n"
        f"GROUND TRUTH:\n{sample.ground_truth}\n\nCONTEXT:\n{context}"
    )
    score, reason = _ask_score(prompt)
    return EvalResult(metric="context_recall", score=score, detail={"reason": reason})


# ---------------------------------------------------------------------------
# Metric Registry — All available evaluation metrics
# ---------------------------------------------------------------------------
# This list is iterated over in evaluate_sample() to compute all metrics at once.
# To add a new metric, define the function above and append it here.
# ---------------------------------------------------------------------------
ALL_METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def evaluate_sample(sample: EvalSample) -> list[EvalResult]:
    """
    Run ALL evaluation metrics on a single sample.

    This is a convenience function that evaluates one question-answer pair
    against all four RAGAS-style metrics.

    Args:
        sample: An EvalSample with question, answer, contexts, and optionally ground_truth.

    Returns:
        list[EvalResult]: One EvalResult per metric, each containing the metric name,
                         score (0.0-1.0), and the judge's reasoning.
    """
    return [metric(sample) for metric in ALL_METRICS]
