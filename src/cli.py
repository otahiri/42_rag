"""Python Fire CLI and FastAPI interface for the RAG pipeline."""

import logging

import json
from pydantic import TypeAdapter, ValidationError
from tqdm import tqdm
from typing import cast

from src.models import MinimalAnswer, StudentSearchResultsAndAnswer
from .evaluate import evaluate_search_result
from .answer import ModelInterface

from src import (
    Corpus,
    VectorCorpus,
    CorpusError,
    MinimalSearchResults,
    LexicalSearch,
    HybridSearch,
    CliError,
    MinimalSource,
    StudentSearchResults,
    UnansweredQuestion,
    RagDataset,
    AnsweredQuestion,
)
from pathlib import Path

from src.search.models import Search
from fastapi import FastAPI, Form
import uvicorn
from typing import Any

for lib in (
    "httpx",
    "httpcore",
    "huggingface_hub",
    "sentence_transformers",
    "urllib3",
    "filelock",
    "transformers",
):
    logging.getLogger(lib).setLevel(logging.ERROR)


class CLIWrapper:
    """
    Coordinate indexing, retrieval, answer generation, evaluation, and API use.
    """

    def __init__(self) -> None:
        """Initialize the CLI wrapper and load or create the search cache."""
        self.first_run: bool = True
        self.corpus: Corpus
        self.search_algo: Search
        self.search_cache_path = Path("data/cache/search_cache.json")
        self.search_cache_adapter = TypeAdapter(dict[str, list[MinimalSource]])
        self.search_cache_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.search_cache_path.exists():
            self.search_cache_path.touch(exist_ok=True)
            self.search_cache_path.write_text("{}")
        try:
            self.search_cache: dict[str, list[MinimalSource]] = (
                self.search_cache_adapter.validate_json(
                    self.search_cache_path.read_bytes()
                )
            )
        except ValidationError:
            logging.warning("invalid cache file resetting cache")
            self.search_cache_path.unlink(missing_ok=True)
            self.search_cache_path.touch(exist_ok=True)
            self.search_cache_path.write_text("{}")
            self.search_cache = self.search_cache_adapter.validate_json(
                self.search_cache_path.read_bytes()
            )

    def load_library(self, search_type: str) -> None:
        """Load the corpus and construct the requested search algorithm.

        Args:
            search_type: Retrieval mode, either lexical or hybrid.
        """
        self.corpus = Corpus.load_cache()
        if search_type == "lexical":
            self.search_algo = LexicalSearch(self.corpus)
        else:
            self.search_algo = HybridSearch(self.corpus)

    @staticmethod
    def check_k(k: int) -> int:
        """Validate a requested number of search results.

        Args:
            k: Requested result count.

        Returns:
            Valid integer result count.

        Raises:
            CliError: If k cannot be converted to an integer.
        """
        try:
            k = int(k)
        except ValueError:
            raise CliError("k is not valid int")
        if 1 > k or k > 10:
            logging.warning(
                "k can't be less than 1 or more than 10 using default value"
            )
            return 10
        return k

    @staticmethod
    def check_max_size(max_chunk_size: int) -> int:
        """Validate a requested maximum chunk size.

        Args:
            max_chunk_size: Requested character size.

        Returns:
            Valid chunk size.

        Raises:
            CliError: If the size cannot be converted to an integer.
        """
        try:
            max_chunk_size = int(max_chunk_size)
        except ValueError:
            raise CliError("k is not valid int")
        if 500 > max_chunk_size or max_chunk_size > 2000:
            logging.warning(
                "size can't be less than 500 or more than 2k using default"
            )
            return 2000
        return max_chunk_size

    def index(self, max_chunk_size: int, search_type: str = "lexical") -> None:
        """Build or refresh the corpus and optional semantic index.

        Args:
            max_chunk_size: Maximum character size for source chunks.
            search_type: Index type, either lexical or hybrid.

        Raises:
            CorpusError: If search_type is invalid.
        """
        self.search_cache_path.unlink(missing_ok=True)
        if search_type not in ["lexical", "hybrid"]:
            raise CorpusError("search type is invalid")
        self.corpus = Corpus.build_refresh(max_chunk_size=max_chunk_size)
        if search_type == "hybrid":
            self.vector_corpus = VectorCorpus()
            self.vector_corpus.sync_db(self.corpus)

    def cache_search(
        self,
        query: str,
        k: int,
        search_type: str,
        resources: list[MinimalSource],
    ) -> None:
        """Persist one search query and its source results.

        Args:
            query: Search query text.
            k: Number of requested results.
            search_type: Retrieval algorithm used.
            resources: Retrieved source spans.
        """
        try:
            self.search_cache[" ".join([query, str(k), search_type])] = (
                resources
            )
            self.search_cache_path.write_bytes(
                self.search_cache_adapter.dump_json(self.search_cache)
            )
        except OSError:
            logging.warning("could not save cached search results")

    def search(
        self, query: str, k: int, search_type: str = "lexical"
    ) -> MinimalSearchResults:
        """Search the indexed corpus for one query.

        Args:
            query: Search query text.
            k: Number of requested results.
            search_type: Retrieval algorithm, either lexical or hybrid.

        Returns:
            Search result containing the query and retrieved sources.

        Raises:
            CliError: If the query or search mode is invalid.
        """
        k = self.check_k(k)
        current_key = " ".join([query, str(k), search_type])
        if current_key in self.search_cache.keys():
            return MinimalSearchResults(
                question=query,
                retrieved_sources=self.search_cache[current_key],
                question_id="",
            )
        if self.first_run:
            self.load_library(search_type)
            self.first_run = False
        if search_type not in ["lexical", "hybrid"]:
            raise CliError("search type is invalid")
        if not query:
            raise CliError("empty query is not vlaid")
        resources = self.search_algo.score_k(query, k)
        self.cache_search(query, k, search_type, resources)
        self.search_cache_path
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
        """Search all questions in a JSON dataset and write the results.

        Args:
            dataset_path: Path to the unanswered-question dataset.
            k: Number of sources requested per question.
            save_directory: Directory for the result JSON file.
            search_type: Retrieval algorithm, either lexical or hybrid.

        Raises:
            CliError: If the dataset or output cannot be handled.
        """
        k = self.check_k(k)
        dataset = Path(dataset_path)
        if not dataset.exists():
            raise CliError("dataset does not exist")
        adapter = TypeAdapter(list[UnansweredQuestion])
        try:
            raw_dict = json.load(dataset.open("r"))
            questions = adapter.validate_python(raw_dict["rag_questions"])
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
        except Exception:
            raise CliError("could not save results")

    def answer(self, query: str, k: int, search_type: str = "lexical") -> str:
        """Retrieve context and generate an answer for one query.

        Args:
            query: User question.
            k: Number of sources to retrieve.
            search_type: Retrieval algorithm, either lexical or hybrid.

        Returns:
            Generated answer text.
        """
        k = self.check_k(k)
        if not query:
            raise CliError("query empty")
        model = ModelInterface()
        return model.answer(
            query, self.search(query, k, search_type).retrieved_sources
        )

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """Generate answers for a dataset of existing search results.

        Args:
            student_search_results_path: Path to a StudentSearchResults file.
            save_directory: Directory for the answer result JSON file.

        Raises:
            CliError: If input or output files cannot be handled.
        """
        student_search_res_path = Path(student_search_results_path)
        model = ModelInterface()
        try:
            student_search_results: StudentSearchResults = (
                StudentSearchResults.model_validate_json(
                    student_search_res_path.read_text()
                )
            )
        except (ValidationError, OSError):
            raise CliError("could not load student search result")
        student_answer_result: StudentSearchResultsAndAnswer = (
            StudentSearchResultsAndAnswer(
                search_results=[], k=student_search_results.k
            )
        )
        for result in tqdm(student_search_results.search_results):
            query = result.question
            resources = result.retrieved_sources
            student_answer_result.search_results.append(
                MinimalAnswer(
                    question=query,
                    question_id=result.question_id,
                    retrieved_sources=resources,
                    answer=model.answer(query, resources),
                )
            )
        try:
            save_dir = Path(save_directory)
            if save_dir.is_file():
                raise CliError(
                    "file detected with same name as save directory"
                )
            if not save_dir.exists():
                save_dir.mkdir(parents=True)
            save_path = save_dir / student_search_res_path.name
            if save_path.is_dir():
                raise CliError(
                    "directory with same name as save file detected"
                )
            if not save_path.exists():
                save_path.touch()
            save_path.write_text(
                student_answer_result.model_dump_json(indent=4)
            )
        except OSError:
            raise CliError("could not save results")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> float:
        """Calculate local answerable-source recall for student search results.

        Args:
            student_search_results_path: Path to the student search JSON.
            dataset_path: Path to the ground-truth answered dataset.

        Returns:
            Fraction of questions with at least 1 matching ground-truth source.

        Raises:
            CliError: If input datasets or search results cannot be loaded.
        """
        valid_search = 0
        try:
            rag_adapter = TypeAdapter(list[AnsweredQuestion])
            raw = json.load(Path(dataset_path).open())
            answered_questions: list[AnsweredQuestion] = (
                rag_adapter.validate_python(raw.get("rag_questions", []))
            )
            rag_dataset = RagDataset(
                rag_questions=cast(
                    list[AnsweredQuestion | UnansweredQuestion],
                    answered_questions,
                )
            )
        except (OSError, ValidationError, KeyError):
            raise CliError("could not load ground truth")
        try:
            student_search_results = StudentSearchResults.model_validate_json(
                Path(student_search_results_path).read_text()
            )
        except (OSError, ValidationError):
            raise CliError("could not load ground truth")
        if not len(student_search_results.search_results):
            raise CliError("student search is empty")

        for question_result in tqdm(student_search_results.search_results):
            try:
                ground_truth = next(
                    truth
                    for truth in rag_dataset.rag_questions
                    if truth.question_id == question_result.question_id
                )
            except StopIteration:
                raise CliError("could not find question")
            valid_search += int(
                evaluate_search_result(
                    question_result.retrieved_sources,
                    cast(AnsweredQuestion, ground_truth).sources,
                )
            )
        return valid_search / len(student_search_results.search_results)

    def run_api(self) -> None:
        """Run the local FastAPI server for search and answer operations."""
        app = FastAPI(
            title="RAG_API", description="an api entry point for rag system"
        )

        @app.post("/search")
        def search(
            query: str = Form(...),
            k: int = Form(1),
            search_type: str = Form("lexical"),
        ) -> Any:
            """Search the indexed library through the API.

            Args:
                query: The query to search for.
                k: The number of results to return.
                search_type: The search strategy; defaults to lexical search.

            Returns:
                MinimalSearchResults object
            """
            return self.search(query, k, search_type)

        @app.post("/answer")
        def answer(
            query: str = Form(...),
            k: int = Form(1),
        ) -> Any:
            """Answer a query through the API.

            Args:
                query: The query to answer.
                k: The number of results to retrieve for context.

            Returns:
                A MinimalAnswer object
            """
            return self.answer(query, k)

        uvicorn.run(app)
