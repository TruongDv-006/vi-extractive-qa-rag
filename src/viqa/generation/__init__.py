"""Module sinh câu trả lời và tương tác với LLM."""

from viqa.generation.llm import LLMGenerator
from viqa.generation.postprocess import (
    clean_raw_output,
    extract_citations,
    is_refusal,
    parse_output,
)
from viqa.generation.prompts import (
    CLOSED_BOOK_UNKNOWN,
    REFUSAL_RESPONSE,
    build_prompt,
    format_passages,
)

__all__ = [
    "LLMGenerator",
    "build_prompt",
    "format_passages",
    "REFUSAL_RESPONSE",
    "CLOSED_BOOK_UNKNOWN",
    "clean_raw_output",
    "extract_citations",
    "is_refusal",
    "parse_output",
]
