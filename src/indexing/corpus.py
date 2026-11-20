import logging
import pathlib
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


class Corpus(BaseModel):
    lib_path: Path = Path("data/raw")
    model_config = ConfigDict(arbitrary_types_allowed=True)
    chunks: dict[str, MinimalSource] = Field(default_factory=dict)
    inverted_index: dict[str, list[str]] = Field(default_factory=dict)
    cache_path: Path = Path("data/processed/corpus.json")
    term_freq: dict = Field(default_factory=dict)
    tf_idf: dict[str, float] = Field(default_factory=dict)
    max_chunk_size: int
    file_lookup: dict[str, list[str]] = Field(default_factory=dict)
    rebuild: bool = Field(False)

    @model_validator(mode="after")
    def build_or_load(self) -> "Corpus":
        cached = self.load()
        if not cached:
            self.index_lib()
            return self
        else:
            self.check_cached_files()
            return self

    def load(self) -> "Corpus | None":
        if self.cache_path.exists():
            adapter: TypeAdapter = TypeAdapter("Corpus")
            try:
                cached = adapter.validate_json(self.cache_path.read_text())

            except (OSError, ValidationError):
                logging.log(logging.WARNING, "invalid cache file, reindexing.")
                return None

        return None

    def index_lib(self) -> None:
        parser = Parser(Language(tspy()))
        for file in get_files(self.lib_path):
            if file.suffix == ".py":
                chunks = chunk_python(file, self.max_chunk_size, parser)
            if file.suffix in [".md", ".txt"]:
                chunks = chunk_markdown(file, self.max_chunk_size)
            self.file_lookup[file.as_posix()] = list(chunks.keys())

            chunks = {
                key: value
                for key, value in chunks.items()
                if value.last_character_index - value.first_character_index
            }
            self.chunks.update(chunks)

    def check_cached_files(self) -> None:
        pass
