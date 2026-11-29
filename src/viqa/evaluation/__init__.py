"""Các metric đánh giá cho dự án ViQA-RAG."""

from viqa.evaluation import hallucination
from viqa.evaluation.qa_metrics import evaluate as evaluate_qa
from viqa.evaluation.rag_metrics import contains_match, evaluate_rag

__all__ = [
    "evaluate_qa",
    "evaluate_rag",
    "contains_match",
    "hallucination",
]
