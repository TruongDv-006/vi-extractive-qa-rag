"""Module sinh câu trả lời và tương tác với LLM."""

from viqa.generation.llm import LLMGenerator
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
]
