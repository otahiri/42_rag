"""corpus model containing all the tools the corpus needs"""

from functools import lru_cache

from numpy import printoptions
from tqdm import tqdm
from collections import Counter
import logging
from hashlib import sha256
import math
from typing_extensions import Self
from pydantic import (
    Field,
    BaseModel,
    ValidationError,
    model_validator,
    ConfigDict,
)
from pathlib import Path

from src.indexing import get_files, chunk_markdown, chunk_python
from src import MinimalSource
from tree_sitter import Parser, Language
from tree_sitter_python import language as tspy

from src.models import BaseError, CorpusError


class Corpus(BaseModel):
    """corpus model containing values processed from raw library

    Attributes:
        lib_path: path to raw library
        chunks: dictionary ids as keys and MinimalSource object as value
        file_hash: hash for each file used for incremental indexing
        file_lookup: dictionary containing file path
            and chunks that were made from said file
        inverted_index: dictionary lookup used to find chunks
            that containing each term
        cache_path: path to cache of corpus
        term_freq: term frequnce for each term in each chunk
        max_chunk_size: max size chunks can be
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    lib_path: Path = Path("data/raw")
    tf_idf: dict[str, float] = Field(default_factory=dict)
    chunks: dict[str, MinimalSource] = Field(default_factory=dict)
    file_hash: dict[str, str] = Field(default_factory=dict)
    file_lookup: dict[str, list[str]] = Field(default_factory=dict)
    inverted_index: dict[str, set[str]] = Field(default_factory=dict)
    cache_path: Path = Path("data/processed/corpus.json")
    term_freq: dict = Field(default_factory=dict)
    average_dl: float = 0.0
    max_chunk_size: int

    @classmethod
    def build_refresh(cls, max_chunk_size: int) -> "Corpus":
        """load cached corpus or create new one
        Returns:
            the corpus object
        """
        try:
            corpus = cls.load_cache()
            return corpus.check_cached_files(corpus)
        except BaseError as error:
            error()

            corpus = cls(max_chunk_size=max_chunk_size)
            corpus.index_lib()
            corpus.set_terms_info()

            for word in corpus.inverted_index.keys():
                corpus.tf_idf[word] = corpus.calculate_tf_idf(word)
            corpus.average_dl = sum(
                len(chunk.terms) for chunk in corpus.chunks.values()
            ) / len(corpus.chunks)
        try:
            corpus.cache_path.write_text(corpus.model_dump_json())
        except OSError:
            raise CorpusError("could not save corpus")
        return corpus

    @classmethod
    def load_cache(
        cls, cache_path: str = "data/processed/corpus.json"
    ) -> "Corpus":
        """load the cached corpus

        Returns:
            loaded CorpusCache object

        Raises:
            CorpusError: when cached does not exist or not valid
        """
        cache = Path(cache_path)
        if cache.exists():
            try:
                return cls.model_validate_json(cache.read_text())
            except OSError:
                raise CorpusError("invalid cache path")
            except ValidationError:
                raise CorpusError("faulty json detected")
        raise CorpusError("cache path does not exists")

    def set_terms_info(self) -> None:
        """set term frequncy and inverted index for each term"""
        self.inverted_index = dict()
        self.term_freq = dict()
        for key, chunk in self.chunks.items():
            unique_words = set(chunk.terms)
            for word in unique_words:
                self.inverted_index.setdefault(word, set()).add(key)
            self.term_freq[key] = dict(Counter(chunk.terms))

    def index_lib(self) -> Self:
        """index library fresh

        Returns:
            indexed library aka corpus object
        """
        parser = Parser(Language(tspy()))
        for file in tqdm(get_files(self.lib_path)):
            self.index_file(file, parser)
        return self

    def copy_fields(self, cached: "Corpus") -> None:
        for field in type(self).model_fields:
            setattr(self, field, getattr(cached, field))

    def check_cached_files(self, cached: "Corpus") -> "Corpus":
        """check cached files and terminate old useless files

        Args:
            cached: cached corpus object containing old info

        Returns:
            valid corpus object
        """
        if cached.max_chunk_size != self.max_chunk_size:
            return self.index_lib()
        parser = Parser(Language(tspy()))
        self.copy_fields(cached)
        for file in tqdm(get_files(self.lib_path)):
            old_hash = self.file_hash.get(file.as_posix(), "")
            if not old_hash:
                self.index_file(file, parser)
                continue
            new_hash = sha256(file.read_bytes()).hexdigest()
            if old_hash != new_hash:
                for chunk_id in self.file_lookup.get(file.as_posix(), set()):
                    del self.chunks[chunk_id]
                self.index_file(file, parser)
        return self

    def index_file(self, file: Path, parser: Parser) -> None:
        try:
            if file.suffix == ".py":
                chunks = chunk_python(file, self.max_chunk_size, parser)
            elif file.suffix in [".md", ".txt"]:
                chunks = chunk_markdown(file, self.max_chunk_size)
            else:
                return
            chunks = {
                key: value
                for key, value in chunks.items()
                if value.last_character_index - value.first_character_index
            }
            self.file_lookup[file.as_posix()] = list(chunks.keys())
            self.chunks.update(chunks)

        except OSError:
            logging.log(
                logging.WARNING, "invalid file detected, file will be skipped"
            )
            return

        self.file_hash[file.as_posix()] = sha256(file.read_bytes()).hexdigest()

    def read_txt(self, chunk: MinimalSource) -> str:
        text = ""
        try:
            full_text = self._file_text(chunk.file_path)
            if full_text:
                text = full_text[
                    chunk.first_character_index : chunk.last_character_index
                ]
        except OSError:
            raise CorpusError("could not read file")
        return text

    def calculate_tf_idf(self, word: str) -> float:
        numerator = len(self.chunks) - len(self.inverted_index[word]) + 0.5
        denominator = len(self.inverted_index[word]) + 0.5
        return math.log((numerator / denominator) + 1)

    @staticmethod
    @lru_cache(maxsize=64)
    def _file_text(file_path: str) -> str:
        file = Path(file_path)
        if file.exists():
            return file.read_text()
        return ""
