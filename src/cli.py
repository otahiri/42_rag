import logging

import json
from pydantic import TypeAdapter
from tqdm import tqdm

from src import (
    Corpus,
    VectorCorpus,
    CorpusError,
    MinimalSearchResults,
    LexicalSearch,
    SemanticSearch,
    HybridSeach,
)
from src.indexing import corpus
from src.models import CliError, StudentSearchResults, UnansweredQuestion
from pathlib import Path


class CLIWrapper:
    def __init__(self) -> None:
        self.corpus: Corpus
        self.vector_corpus: VectorCorpus
        self.lexical_search: LexicalSearch
        self.semantic_search: SemanticSearch
        self.hybrid_search: HybridSeach

    def load_library(self) -> None:
        self.corpus = Corpus.load_cache()
        self.vector_corpus = VectorCorpus()
        self.lexical_search = LexicalSearch(self.corpus)
        self.semantic_search = SemanticSearch(self.vector_corpus, self.corpus)
        self.hybrid_search = HybridSeach(
            self.semantic_search, self.lexical_search, self.corpus
        )

    @staticmethod
    def check_k(k: int) -> int:
        try:
            k = int(k)
        except ValueError:
            raise CliError("k is not valid int")
        if 0 < k > 10:
            logging.warning(
                "k can't be less than 1 or more than 10 using default value"
            )
            return 10
        return k

    @staticmethod
    def check_max_size(max_chunk_size: int) -> int:
        try:
            max_chunk_size = int(max_chunk_size)
        except ValueError:
            raise CliError("k is not valid int")
        if 500 < max_chunk_size > 2000:
            logging.warning(
                "size can't be less than 500 or more than 2k using default"
            )
            return 2000
        return max_chunk_size

    def index(self, max_chunk_size: int, search_type: str = "lexical"):
        if search_type not in ["lexical", "hybrid"]:
            raise CorpusError("search type is invalid")
        self.corpus = Corpus.build_refresh(max_chunk_size=max_chunk_size)
        if search_type == "hybrid":
            self.vector_corpus = VectorCorpus()
            self.vector_corpus.sync_db(self.corpus)

    def search(
        self, query: str, k: int, search_type: str = "lexical"
    ) -> MinimalSearchResults:
        self.load_library()
        if search_type not in ["lexical", "hybrid"]:
            raise CliError("search type is invalid")
        if not query:
            raise CliError("empty query is not vlaid")
        if search_type == "lexical":
            resources = self.lexical_search.score_k(query, k)
        else:
            resources = self.hybrid_search.score_k(query, k)
        return MinimalSearchResults(
            question=query, retrieved_sources=resources, question_id=""
        )

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
        search_type: str = "lexical",
    ) -> None:
        dataset = Path(dataset_path)
        if not dataset.exists():
            raise CliError("dataset does not exist")
        adapter = TypeAdapter(list[UnansweredQuestion])
        try:
            raw_dict = json.load(dataset.open("r"))
            questions = adapter.validate_json(raw_dict["rag_questions"])
        except OSError:
            raise CliError("cannot read dataset")
        except KeyError:
            raise CliError("invalid dataset")
        results = StudentSearchResults(search_results=[], k=k)
        for question in tqdm(questions):
            res = self.search(question.question, k, search_type)
            res.question_id = question.question_id
            results.search_results.append(res)
        try:
            save_dir = Path(save_directory)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / dataset.name
            save_path.write_text(results.model_dump_json(indent=4))
        except OSError:
            CliError("could not save results")

    def answer(self, query: str, k: int):
        print(query, k)

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ):
        print(student_search_results_path, save_directory)

    def evaluate(self, student_search_results_path: str, dataset_path: str):
        print(student_search_results_path, dataset_path)
