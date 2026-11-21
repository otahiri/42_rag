from abc import ABC, abstractmethod
from src.models import MinimalSource
import heapq


class Search(ABC):
    @abstractmethod
    def get_all_scores(self, query: str) -> dict: ...

    def get_top_k(self, query: str, k: int) -> list[str]:
        scores = self.get_all_scores(query)
        return heapq.nlargest(k, scores, key=lambda x: scores[x])
