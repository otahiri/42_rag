from src.indexing import Corpus
from src.indexing.vector_db import VectorCorpus
from src.models import CorpusError


class SemanticSearch:
    def __init__(self, corpus: Corpus) -> None:
        self.vec_corpus = VectorCorpus()
        if self.vec_corpus.collection.count() == 0:
            raise CorpusError(
                "vector database is empty index using hybrid search type first"
            )
        self.corpus = corpus

    def get_all_scores(self, query: str) -> dict:
        return self.vec_corpus.get_top_x(query)
