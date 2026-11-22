from src.indexing import Corpus
from src.indexing.vector_db import VectorCorpus


class SemanticSearch():
    def __init__(self, corpus: Corpus) -> None:
        self.vec_corpus = VectorCorpus()
        self.corpus = corpus

    def get_all_scores(self, query: str) -> dict:
        return self.vec_corpus.get_top_x(query)
