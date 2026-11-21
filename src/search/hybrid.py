from src.indexing.corpus import Corpus
from src import MinimalSource

from .lexical import  LexicalSearch
from .semantic import SemanticSearch

from .models import Search


class HybridSeach(Search):
    def __init__(
            self, semantic: SemanticSearch, lexical: LexicalSearch, corpus: Corpus
    ) -> None:
        self.semantic = semantic
        self.lexical = lexical
        self.corpus = corpus

    def score_k(self, query: str, k: int) -> list[MinimalSource]:
        top_k = self.get_top_k(query, k)
        return [self.corpus.chunks[key] for key in top_k]

    def get_all_scores(self, query: str) -> dict:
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
        return 0.0 if rank is None else 1 / (60 + rank)
