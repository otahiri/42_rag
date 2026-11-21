from src.models import MinimalSource
from src.indexing import tokenize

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
        return {
            key: self.query_score(query, chunk)
            for key, chunk in self.corpus.chunks.items()
        }

    def query_score(self, query: str, chunk: MinimalSource) -> float:
        terms = tokenize(query)
        return sum(self.word_score(word, chunk) for word in terms)

    def word_score(self, word, chunk: MinimalSource) -> float:
        if word not in chunk.terms:
            return 0.0
        idf = self.corpus.tf_idf[word]
        numerator = self.corpus.term_freq[word] * (self.k + 1)
        denomenator = self.corpus.term_freq[word] + self.k * (
            1 - self.b + self.b * (len(chunk.terms) / self.corpus.average_dl)
        )

        return idf * (numerator / denomenator)
