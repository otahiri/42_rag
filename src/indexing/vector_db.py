import logging

import chromadb
from chromadb.api.types import EmbeddingFunction, Documents
from chromadb import Collection
from sentence_transformers import SentenceTransformer
from typing import Any
from tqdm import tqdm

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
    """corpus handeling vector database and querying

    Attributes:
        client: presistent client to make the collection
        collection: the database collection
    """

    def __init__(self) -> None:
        self.client = chromadb.PersistentClient("./data/chroma")
        self.collection: Collection = self.client.get_or_create_collection(
            "semantic_corpus", embedding_function=OptimizedEmbedder()
        )

    def sync_db(self, corpus: Corpus) -> None:
        existing_ids = set(self.collection.get(include=[])["ids"])
        wanted = set(corpus.chunks)
        stale_chunks = list(existing_ids - wanted)
        if stale_chunks:
            if len(stale_chunks) == self.collection.count():
                self.client.delete_collection("semantic_corpus")
                self.collection = self.client.create_collection(
                    "semantic_corpus"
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
