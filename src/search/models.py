"""Abstract interface shared by corpus retrieval implementations."""

from abc import ABC, abstractmethod
import heapq


class Search(ABC):
    """Abstract base class for retrieval algorithms.

    Implementations return chunk scores and expose a shared top-k selector.
    """

    @abstractmethod
    def get_all_scores(self, query: str) -> dict:
        """Return relevance scores for chunks matching a query.

        Args:
            query: Search query text.

        Returns:
            Mapping of chunk identifiers to relevance scores.
        """
        ...

    @abstractmethod
    def score_k(self, query: str, k: int) -> list:
        """Return the top-k source spans for a query.

        Args:
            query: Search query text.
            k: Maximum number of source spans to return.

        Returns:
            Ordered list of source spans.
        """
        ...

    def get_top_k(self, query: str, k: int) -> list[str]:
        """Select chunk identifiers with the highest relevance scores.

        Args:
            query: Search query text.
            k: Maximum number of identifiers to return.

        Returns:
            Ordered list of chunk identifiers.
        """
        scores = self.get_all_scores(query)
        return heapq.nlargest(k, scores, key=lambda x: scores[x])
