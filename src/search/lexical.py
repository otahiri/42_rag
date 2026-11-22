from src.models import MinimalSource
from src.indexing import tokenize
from functools import lru_cache

from .models import Search
from src.indexing import Corpus


class LexicalSearch(Search):
    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.k = 1.75
        self.b = 0.75

    def score_k(self, query: str, k: int) -> list[MinimalSource]:
        top_k = self.get_top_k(query, k)
        return [self.corpus.chunks[key] for key in top_k]

    def get_all_scores(self, query: str) -> dict:
        terms = tokenize(query)
        valid_chunks: set[str] = set()
        for term in terms:
            valid_chunks = valid_chunks.union(
                self.corpus.inverted_index.get(term, set())
            )
        return {
            key: self.query_score(terms, self.corpus.chunks[key].terms, key)
            for key in valid_chunks
        }

    def query_score(
        self, query_terms: list[str], chunk_terms: list[str], chunk_id: str
    ) -> float:
        return sum(
            self.word_score(word, chunk_id)
            for word in query_terms
            if word in chunk_terms
        )

    def word_score(self, word, chunk_id: str) -> float:
        idf = self.corpus.tf_idf[word]
        numerator = self.corpus.term_freq[chunk_id][word] * (self.k + 1)
        denomenator = self.corpus.term_freq[chunk_id][word] + self.k * (
            self.corpus.doc_ln[chunk_id]
        )

        return idf * (numerator / denomenator)
