"""Public package interface for the RAG system.

This module exposes corpus, retrieval, evaluation, and Pydantic data models
to callers that do not need to know about their internal package layout.
"""

from .models import (
    BaseError,
    ArgError,
    CorpusError,
    CliError,
    MinimalSource,
    UnansweredQuestion,
    AnsweredQuestion,
    RagDataset,
    MinimalSearchResults,
    MinimalAnswer,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .indexing import Corpus, VectorCorpus
from .search import SemanticSearch, HybridSearch, LexicalSearch
from .evaluate import evaluate_search_result

__all__ = [
    "BaseError",
    "CorpusError",
    "ArgError",
    "MinimalSource",
    "UnansweredQuestion",
    "AnsweredQuestion",
    "RagDataset",
    "MinimalSearchResults",
    "MinimalAnswer",
    "StudentSearchResults",
    "StudentSearchResultsAndAnswer",
    "CliError",
    "Corpus",
    "VectorCorpus",
    "SemanticSearch",
    "HybridSearch",
    "LexicalSearch",
    "evaluate_search_result",
]
