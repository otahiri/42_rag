"""Pydantic models and application exceptions used across the RAG pipeline."""

import logging
from logging import ERROR
from pydantic import BaseModel, Field
import uuid
from typing import List


class BaseError(Exception):
    """Base exception for expected application and CLI errors.

    Attributes:
        msg: Human-readable error message.
    """

    def __init__(self, msg: str) -> None:
        """Initialize the error.

        Args:
            msg: Human-readable error message.
        """
        self.msg = msg

    def __call__(self) -> None:
        """Log the error message at the error level."""
        logging.log(ERROR, msg=self.msg)


class ArgError(BaseError):
    """Exception raised for invalid command-line arguments."""


class CorpusError(BaseError):
    """Exception raised for corpus indexing or loading failures."""


class CliError(BaseError):
    """Exception raised for invalid or failed CLI operations."""


class MinimalSource(BaseModel):
    """Location of a source span in an indexed file.

    Attributes:
        file_path: Path to the source file.
        first_character_index: first character offset where the span starts.
        last_character_index: Character offset where the span ends.
        terms: Optional normalized terms found in the source span.
    """

    file_path: str
    first_character_index: int
    last_character_index: int
    terms: list[str] = Field(default_factory=list)


class UnansweredQuestion(BaseModel):
    """A RAG question that does not yet contain an answer or sources.

    Attributes:
        question_id: Stable identifier for the question.
        question: Text of the question.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A RAG question with retrieved sources and a reference answer.

    Attributes:
        sources: Ground-truth source spans.
        answer: Reference answer text.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Container for unanswered or answered RAG questions."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Search results for one RAG question.

    Attributes:
        question_id: Identifier associated with the question.
        question: Text used for retrieval.
        retrieved_sources: Source spans ordered by relevance.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results and generated answer for one RAG question."""

    answer: str


class StudentSearchResults(BaseModel):
    """Search output for a complete RAG dataset.

    Attributes:
        search_results: Per-question retrieval results.
        k: Number of sources requested per question.
    """

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Search and answer output for a complete RAG dataset.

    Attributes:
        search_results: Per-question retrieval results and answers.
        k: Number of sources requested per question.
    """
    search_results: List[MinimalAnswer]
    k: int
