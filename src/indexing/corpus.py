"""Corpus model for indexing, caching, and lexical index statistics."""

from functools import lru_cache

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
    doc_ln: dict = Field(default_factory=dict)

    max_chunk_size: int

    @classmethod
    def build_refresh(cls, max_chunk_size: int) -> "Corpus":
        """load cached corpus or create new one

        Args:
            max_chunk_size: Maximum character size for each source chunk.

        Returns:
            Refreshed corpus object.
        """
        fresh = cls(max_chunk_size=max_chunk_size)
        try:
            cache = cls.load_cache()
            corpus = fresh.check_cached_files(cache)
        except BaseError as error:
            error()
            corpus = fresh.index_lib()
        corpus.finalize()
        corpus.save()
        return corpus

    def finalize(self) -> None:
        """
        Rebuild terms frequency, inverse document frequencies, and length data.
        """
        if not len(self.chunks):
            raise CorpusError("empty chunks")
        self.set_terms_info()
        self.tf_idf = {
            word: self.calculate_tf_idf(word)
            for word in self.inverted_index.keys()
        }
        average_dl = sum(
            len(chunk.terms) for chunk in self.chunks.values()
        ) / len(self.chunks)
        for key, chunk in self.chunks.items():
            self.doc_ln[key] = (
                1 - 0.75 + 0.75 * (len(chunk.terms) / average_dl)
            )

    def save(
        self,
    ) -> None:
        """Persist the corpus to its configured JSON cache path.

        Raises:
            CorpusError: If the cache cannot be written.
        """
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(self.model_dump_json())
        except OSError:
            raise CorpusError("could not save corpus")

    @classmethod
    def load_cache(
        cls, cache_path: str = "data/processed/corpus.json"
    ) -> "Corpus":
        """Load a cached corpus from JSON.

        Args:
            cache_path: Path to the serialized corpus.

        Returns:
            Loaded and validated corpus object.

        Raises:
            CorpusError: If the cache path or JSON is invalid.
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
        """Build term frequencies and the inverted term index."""
        self.inverted_index = dict()
        self.term_freq = dict()
        for key, chunk in self.chunks.items():
            unique_words = set(chunk.terms)
            for word in unique_words:
                self.inverted_index.setdefault(word, set()).add(key)
            self.term_freq[key] = dict(Counter(chunk.terms))

    def index_lib(self) -> Self:
        """Index every supported source file in the library.

        Returns:
            Freshly indexed corpus object.
        """
        parser = Parser(Language(tspy()))
        for file in tqdm(get_files(self.lib_path)):
            self.index_file(file, parser)
        return self

    def copy_fields(self, cached: "Corpus") -> None:
        """Copy all Pydantic field values from a cached corpus.

        Args:
            cached: Previously indexed corpus.
        """
        for field in type(self).model_fields:
            setattr(self, field, getattr(cached, field))

    def purge_old(self, files: list) -> None:
        """purge old files

        Args:
            files: list of all files in data/raw
        """
        current_files = [file.as_posix() for file in files]
        for file in list(self.file_lookup):
            if file not in current_files:
                self.purge_file(file)

    def purge_file(self, file: str) -> None:
        """delete stale file

        Args:
            file: old file path
        """
        for chunk in self.file_lookup.pop(file, []):
            self.chunks.pop(chunk, None)
        self.file_hash.pop(file, None)

    def check_cached_files(self, cached: "Corpus") -> "Corpus":
        """Refresh only files whose hash or chunk size has changed.

        Args:
            cached: Previously indexed corpus.

        Returns:
            Refreshed corpus object.
        """
        if cached.max_chunk_size != self.max_chunk_size:
            return self.index_lib()
        parser = Parser(Language(tspy()))
        self.copy_fields(cached)
        files = get_files(self.lib_path)
        self.purge_old(files)
        for file in tqdm(files):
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
        """Index one supported file and update its file metadata.

        Args:
            file: Source file to index.
            parser: Tree-sitter parser for Python source.
        """
        try:
            if file.suffix == ".py":
                chunks = chunk_python(file, self.max_chunk_size, parser)
            elif file.suffix in [".md", ".txt"]:
                chunks = chunk_markdown(file, self.max_chunk_size)
            else:
                return
            self.file_lookup[file.as_posix()] = list(chunks.keys())
            self.chunks.update(chunks)

        except OSError:
            logging.log(
                logging.WARNING, "invalid file detected, file will be skipped"
            )
            return

        self.file_hash[file.as_posix()] = sha256(file.read_bytes()).hexdigest()

    def read_txt(self, chunk: MinimalSource) -> str:
        """Read the exact character span represented by a source chunk.

        Args:
            chunk: Source span to read.

        Returns:
            Text contained by the source span.

        Raises:
            CorpusError: If the source file cannot be read.
        """
        text = ""
        try:
            full_text = self._file_text(chunk.file_path)
            if full_text:
                text = full_text[
                    chunk.first_character_index: chunk.last_character_index
                ]
        except OSError:
            raise CorpusError("could not read file")
        return text

    def calculate_tf_idf(self, word: str) -> float:
        """Calculate inverse document frequency for a term.

        Args:
            word: Term to score.

        Returns:
            Smoothed inverse document-frequency value.
        """
        numerator = len(self.chunks) - len(self.inverted_index[word]) + 0.5
        denominator = len(self.inverted_index[word]) + 0.5
        return math.log((numerator / denominator) + 1)

    @staticmethod
    @lru_cache(maxsize=64)
    def _file_text(file_path: str) -> str:
        """Read and cache source-file text.

        Args:
            file_path: Path to the source file.

        Returns:
            File contents, or an empty string when the file is absent.
        """
        file = Path(file_path)
        if file.exists():
            return file.read_text()
        return ""
