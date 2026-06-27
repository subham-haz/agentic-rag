"""
Evaluation Package
==================

Provides offline evaluation of the RAG system's quality using RAGAS-style
LLM-as-judge metrics. These metrics help measure how well the system retrieves
relevant context and generates faithful answers.

Key modules:
    - metrics.py  : Individual metric functions (faithfulness, relevancy, precision, recall)
    - evaluate.py : Evaluation harness that runs the agent over test datasets and reports scores

The four core metrics are:
    1. **Faithfulness**       : Is the answer grounded in the retrieved context? (no hallucination)
    2. **Answer Relevancy**   : Does the answer actually address the user's question?
    3. **Context Precision**  : Are the retrieved chunks relevant to the question?
    4. **Context Recall**     : Does the retrieved context cover the ground-truth answer?
"""
