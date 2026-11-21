from collections import Counter
import logging
from hashlib import sha256
from typing import Self
from pydantic import (
    Field,
    BaseModel,
    ValidationError,
    model_validator,
    ConfigDict,
    TypeAdapter,
)
from pathlib import Path

from src.indexing import get_files, chunk_markdown, chunk_python
from src import MinimalSource
from tree_sitter import Parser, Language
from tree_sitter_python import language as tspy


class CorpusCache(BaseModel):
    max_chunk_size: int
    chunks: dict
    file_hash: dict
    file_lookup: dict


class Corpus(BaseModel):
    lib_path: Path = Path("data/raw")
    model_config = ConfigDict(arbitrary_types_allowed=True)
    chunks: dict[str, MinimalSource] = Field(default_factory=dict)
    file_hash: dict[str, str] = Field(default_factory=dict)
    inverted_index: dict[str, set[str]] = Field(default_factory=dict)
    cache_path: Path = Path("data/processed/corpus.json")
    term_freq: dict = Field(default_factory=dict)
    file_lookup: dict[str, list[str]] = Field(default_factory=dict)
    max_chunk_size: int

    @model_validator(mode="after")
    def build_or_load(self) -> "Corpus":
        cached = self.load()
        if not cached:
            res = self.index_lib()
        else:
            res = self.check_cached_files(cached)
        self.set_terms_info()
        return res

    def load(self) -> CorpusCache | None:
        cached = None
        if self.cache_path.exists():
            adapter: TypeAdapter = TypeAdapter(CorpusCache)
            try:
                cached = adapter.validate_json(self.cache_path.read_text())

            except (OSError, ValidationError):
                logging.log(logging.WARNING, "invalid corpus cache")

        return cached

    def set_terms_info(self) -> None:
        self.inverted_index = dict()
        self.term_freq = dict()
        for key, chunk in self.chunks.items():
            unique_words = set(chunk.terms)
            for word in unique_words:
                self.inverted_index.setdefault(word, set()).add(key)
            self.term_freq[key] = dict(Counter(chunk.terms))

    def index_lib(self) -> Self:
        parser = Parser(Language(tspy()))
        for file in get_files(self.lib_path):
            self.index_file(file, parser)
        return self

    def check_cached_files(self, cached: CorpusCache) -> "Corpus":
        if cached.max_chunk_size != self.max_chunk_size:
            return self.index_lib()
        parser = Parser(Language(tspy()))
        self.chunks = cached.chunks
        self.file_hash = cached.file_hash
        self.file_lookup = cached.file_lookup
        for file in get_files(self.lib_path):
            old_hash = self.file_hash.get(file.as_posix(), "")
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
        file = Path(chunk.file_path)
        try:
            if file.exists():
                return file.read_text()[chunk.first_character_index: chunk.last_character_index]
        except OSError:
            logging.log(logging.WARNING, "could not read file")
        return ""
