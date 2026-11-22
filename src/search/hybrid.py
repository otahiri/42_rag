"""Hybrid retrieval combining lexical and semantic rank scores."""

from src.indexing.corpus import Corpus
from src import MinimalSource

from .lexical import LexicalSearch
from .semantic import SemanticSearch

from .models import Search


class HybridSearch(Search):
    """
    Rank chunks by reciprocal-rank fusion of lexical and semantic results.
    """

    def __init__(self, corpus: Corpus) -> None:
        """Initialize the hybrid retriever.

        Args:
            corpus: Corpus to use for lexical and semantic lookup.
        """
        self.corpus = corpus
        self.lexical = LexicalSearch(corpus)
        self.semantic = SemanticSearch(corpus)

    def score_k(self, query: str, k: int) -> list[MinimalSource]:
        """Return the top-k source spans from fused rankings.

        Args:
            query: Search query text.
            k: Maximum number of spans to return.

        Returns:
            Ordered list of source spans.
        """
        top_k = self.get_top_k(query, k)
        return [self.corpus.chunks[key] for key in top_k]

    def get_all_scores(self, query: str) -> dict:
        """Fuse lexical and semantic chunk rankings.

        Args:
            query: Search query text.

        Returns:
            Mapping of chunk identifiers to fused scores.
        """
        lex_scores = self.lexical.get_all_scores(query)
        semantic_scores = self.semantic.get_all_scores(query)
        lex_ranks = {
            chunk: rank for rank, chunk in enumerate(lex_scores.keys())
        }
        semantic_ranks = {
            chunk: rank for rank, chunk in enumerate(semantic_scores.keys())
        }
        valid_chunks = set(
            list(semantic_scores.keys()) + list(lex_scores.keys())
        )
        return {
            chunk: self.rrf(lex_ranks.get(chunk))
            + self.rrf(semantic_ranks.get(chunk))
            for chunk in valid_chunks
        }

    def rrf(self, rank: int | None) -> float:
        """Convert a ranking position to a reciprocal-rank score.

        Args:
            rank: Zero-based rank, or None when the chunk was not retrieved.

        Returns:
            Reciprocal-rank contribution.
        """
        return 0.0 if rank is None else 1 / (60 + rank)
