"""Semantic retrieval using a persistent vector corpus."""

from src.indexing import Corpus
from src.indexing.vector_db import VectorCorpus
from src.models import CorpusError


class SemanticSearch:
    """Retrieve chunks by semantic vector similarity."""

    def __init__(self, corpus: Corpus) -> None:
        """Initialize semantic search and load the vector collection.

        Args:
            corpus: Corpus associated with the vector collection.

        Raises:
            CorpusError: If the vector collection is empty.
        """
        self.vec_corpus = VectorCorpus()
        if self.vec_corpus.collection.count() == 0:
            raise CorpusError(
                "vector database is empty index using hybrid search type first"
            )
        self.corpus = corpus

    def get_all_scores(self, query: str) -> dict:
        """Retrieve similarity-ranked chunks for a query.

        Args:
            query: Search query text.

        Returns:
            Mapping of chunk identifiers to vector distance scores.
        """
        return self.vec_corpus.get_top_x(query)
