"""Chroma vector index and Sentence Transformer embedding support."""

import chromadb
from chromadb.api.types import EmbeddingFunction, Documents
from chromadb import Collection
from sentence_transformers import SentenceTransformer
from typing import Any
from tqdm import tqdm

from src.indexing.corpus import Corpus


class OptimizedEmbedder(EmbeddingFunction):
    """Generate embeddings with a reusable Sentence Transformer model.

    Attributes:
        model: Loaded Sentence Transformer embedding model.
    """

    def __init__(self) -> None:
        """Load the MiniLM embedding model."""
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def __call__(self, input: Documents) -> Any:
        """Generate embeddings for input documents.

        Args:
            input: Documents to embed.

        Returns:
            Dense embedding vectors.
        """
        embeddings = self.model.encode(
            input, batch_size=4, show_progress_bar=False
        )
        return embeddings


class VectorCorpus:
    """Persistent Chroma corpus for semantic vector search.

    Attributes:
        client: Persistent Chroma client.
        collection: Vector collection containing corpus chunks.
    """

    def __init__(self) -> None:
        """Open or create the persistent semantic corpus collection."""
        self.client = chromadb.PersistentClient("./data/chroma")
        self.collection: Collection = self.client.get_or_create_collection(
            "semantic_corpus", embedding_function=OptimizedEmbedder()
        )

    def sync_db(self, corpus: Corpus) -> None:
        """Synchronize the vector collection with a corpus index.

        Args:
            corpus: Corpus whose current chunk IDs and text should be indexed.
        """
        existing_ids = set(self.collection.get(include=[])["ids"])
        wanted = set(corpus.chunks)
        stale_chunks = list(existing_ids - wanted)
        if stale_chunks:
            if len(stale_chunks) == self.collection.count():
                self.client.delete_collection("semantic_corpus")
                self.collection = self.client.create_collection(
                    "semantic_corpus", embedding_function=OptimizedEmbedder()
                )
            else:
                print("\nremoved old file\n")
                for i in tqdm(range(0, len(stale_chunks), 256)):
                    batch = stale_chunks[i: i + 256]
                    self.collection.delete(ids=batch)

        new_chunks = list(wanted - existing_ids)
        if new_chunks:
            print("embedding chunks")
            for i in tqdm(range(0, len(new_chunks), 256)):
                batch = new_chunks[i: i + 256]
                self.collection.upsert(
                    ids=batch,
                    documents=[
                        corpus.read_txt(corpus.chunks[key]) for key in batch
                    ],
                )

    def get_top_x(self, query: str, count: int = 10000) -> dict:
        """Retrieve vector-similarity matches for a query.

        Args:
            query: Search query text.
            count: Maximum number of results to request.

        Returns:
            Mapping of chunk identifiers to similarity distances.
        """
        count = min(count, self.collection.count())
        if not self.collection.count():
            return dict()
        res = self.collection.query(query_texts=[query], n_results=count)
        if not res["distances"]:
            return dict()
        ids = res["ids"][0]
        distances = res["distances"][0]
        if not distances or not ids:
            return dict()
        return {id: distance for id, distance in zip(ids, distances)}
