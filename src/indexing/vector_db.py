import chromadb
from chromadb.api.types import EmbeddingFunction, Documents
from chromadb import Collection
from sentence_transformers import SentenceTransformer
from typing import Any

from src.indexing.corpus import Corpus


class OptimizedEmbedder(EmbeddingFunction):
    """generate embeddings with a reusable sentence-transformer model.
    Attributes:
        model: embeddin
    """

    def __init__(self) -> None:
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def __call__(self, input: Documents) -> Any:
        """generate embedding for input

        Args:
            input: list of strings

        Returns:
            the output vector
        """
        embeddings = self.model.encode(
            input, batch_size=4, show_progress_bar=False
        )
        return embeddings


class VectorCorpus:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient("./data/chroma")
        self.collection: Collection = self.client.get_or_create_collection(
            "semantic_corpus"
        )

    def sync_db(self, corpus: Corpus) -> None:
        existing_ids = set(self.collection.get()["ids"])
        wanted = set(corpus.chunks)
        old_chunks = list(existing_ids - wanted)
        if old_chunks:
            self.collection.delete(ids=old_chunks)

        new_chunks = list(wanted - existing_ids)
        if new_chunks:
            for i in range(0, len(new_chunks), 265):
                batch = new_chunks[i: i+ 265]
                self.collection.add(ids=batch, documents=[chunk])
