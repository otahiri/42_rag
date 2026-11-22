"""BM25-style lexical retrieval over a cached corpus."""

from src.models import MinimalSource
from src.indexing import tokenize

from .models import Search
from src.indexing import Corpus


class LexicalSearch(Search):
    """Score corpus chunks using BM25-style lexical ranking."""

    def __init__(self, corpus: Corpus) -> None:
        """Initialize the lexical retriever.

        Args:
            corpus: Corpus containing chunks and index statistics.
        """
        self.corpus = corpus
        self.k = 1.75
        self.b = 0.75

    def score_k(self, query: str, k: int) -> list[MinimalSource]:
        """Return the top-k lexical source spans.

        Args:
            query: Search query text.
            k: Maximum number of spans to return.

        Returns:
            Ordered list of source spans.
        """
        top_k = self.get_top_k(query, k)
        return [self.corpus.chunks[key] for key in top_k]

    def get_all_scores(self, query: str) -> dict:
        """Score chunks that contain at least one query term.

        Args:
            query: Search query text.

        Returns:
            Mapping of chunk identifiers to lexical scores.
        """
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
        """Calculate a query score for one chunk.

        Args:
            query_terms: Normalized query terms.
            chunk_terms: Normalized terms in the chunk.
            chunk_id: Identifier of the chunk.

        Returns:
            Sum of the matching term scores.
        """
        return sum(
            self.word_score(word, chunk_id)
            for word in query_terms
            if word in chunk_terms
        )

    def word_score(self, word: str, chunk_id: str) -> float:
        """Calculate the BM25-style score of one term in one chunk.

        Args:
            word: Normalized query term.
            chunk_id: Identifier of the chunk.

        Returns:
            Weighted term score.
        """
        idf = self.corpus.tf_idf[word]
        numerator = self.corpus.term_freq[chunk_id][word] * (self.k + 1)
        denomenator = self.corpus.term_freq[chunk_id][word] + self.k * (
            self.corpus.doc_ln[chunk_id]
        )
        return float(idf * (numerator / denomenator))
