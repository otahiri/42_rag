from src.indexing import Corpus
from src.indexing.vector_db import VectorCorpus
from .models import Search


class SemanticSearch(Search):
    def __init__(self, vec_corpus: VectorCorpus, corpus: Corpus) -> None:
        self.vec_corpus = vec_corpus
        self.corpus = corpus

    def get_all_scores(self, query: str) -> dict:
        return self.vec_corpus.get_top_x(query)
