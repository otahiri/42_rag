from pathlib import Path
from uuid import uuid4

from src import CorpusError
from src import MinimalSource
import re
from tree_sitter import Node, Parser

STOP_WORDS = {
    "me",
    "my",
    "myself",
    "we",
    "our",
    "ours",
    "i",
    "now",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "it",
    "its",
    "itself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
    "what",
    "which",
    "who",
    "whom",
    "this",
    "that",
    "these",
    "those",
    "am",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "having",
    "do",
    "does",
    "did",
    "doing",
    "a",
    "an",
    "the",
    "and",
    "but",
    "if",
    "or",
    "because",
    "as",
    "until",
    "while",
    "of",
    "at",
    "by",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "will",
    "just",
    "don",
    "should",
}


def get_files(lib_path: Path) -> list[Path]:
    files = []
    if not lib_path.exists():
        raise CorpusError("repository path does not exist")
    for file in lib_path.rglob("*"):
        if file.is_file() and file.suffix in [".py", ".md", ".txt"]:
            files.append(file)
    return files


def chunk_markdown(
    file_path: Path, max_chunk_size: int
) -> dict[str, MinimalSource]:
    chunks = sliding_window(
        max_chunk_size, file_path.as_posix(), file_path.read_text()
    )
    return chunks


def chunk_python(
    file_path: Path, max_chunk_size: int, parser: Parser
) -> dict[str, MinimalSource]:
    tree = parser.parse(file_path.read_bytes())
    chunks = recurcive_tree_sitter(
        file_path.as_posix(),
        max_chunk_size,
        tree.root_node,
        file_path.read_bytes(),
    )
    return chunks


def sliding_window(
    max_chunk_size: int, file_path: str, source_text: str
) -> dict[str, MinimalSource]:
    chunks: dict[str, MinimalSource] = dict()
    overlap = max_chunk_size // 3
    for i in range(0, len(source_text), max_chunk_size - overlap):
        end_idx = i + max_chunk_size
        id = str(uuid4())
        chunks[id] = MinimalSource(
            first_character_index=i,
            last_character_index=i + max_chunk_size,
            file_path=file_path,
            terms=tokenize(
                "\n".join(
                    [
                        source_text[i:end_idx],
                        file_path.split("/")[-1],
                    ]
                )
            ),
        )

    return chunks


def recurcive_tree_sitter(
    file_path: str, max_chunk_size: int, node: Node, source_code: bytes
) -> dict[str, MinimalSource]:
    chunks: dict[str, MinimalSource] = dict()
    node_len = node.end_byte - node.start_byte
    if node_len <= max_chunk_size:
        return {
            str(uuid4()): MinimalSource(
                file_path=file_path,
                first_character_index=node.start_byte,
                last_character_index=node.end_byte,
                terms=tokenize(
                    "\n".join(
                        [
                            file_path,
                            source_code[
                                node.start_byte : node.end_byte
                            ].decode(errors="ignore"),
                        ]
                    )
                ),
            )
        }
    children = node.children
    if not children:
        return sliding_window(
            max_chunk_size,
            file_path.split("/")[-1],
            source_code[node.start_byte : node.end_byte].decode(
                errors="ignore"
            ),
        )
    buffer: list[Node] = []
    for child in children:
        child_len = child.end_byte - child.start_byte
        if child_len > max_chunk_size:
            chunks.update(
                recurcive_tree_sitter(
                    file_path, max_chunk_size, child, source_code
                )
            )
            continue
        if buffer:
            new_len = child.end_byte - buffer[0].start_byte
            if new_len > max_chunk_size:
                first_idx = buffer[0].start_byte
                last_idx = buffer[-1].end_byte
                chunks[str(uuid4())] = MinimalSource(
                    file_path=file_path,
                    first_character_index=first_idx,
                    last_character_index=last_idx,
                    terms=tokenize(
                        "\n".join(
                            [
                                file_path.split("/")[-1],
                                source_code[first_idx:last_idx].decode(
                                    errors="ignore"
                                ),
                            ]
                        )
                    ),
                )
                buffer = []

        buffer.append(child)

    if buffer:
        new_len = child.end_byte - buffer[0].start_byte
        first_idx = buffer[0].start_byte
        last_idx = buffer[-1].end_byte
        chunks[str(uuid4())] = MinimalSource(
            file_path=file_path,
            first_character_index=first_idx,
            last_character_index=last_idx,
            terms=tokenize(
                "\n".join(
                    [
                        file_path.split("/")[-1],
                        source_code[first_idx:last_idx].decode(
                            errors="ignore"
                        ),
                    ]
                )
            ),
        )

    return chunks


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text)
    for word in words:
        acr = re.split(r"(?=[A-Z])(?<=[A-Z][a-z])", word)
        if len(acr) > 1:
            words.extend(acr)
        snake = re.split(r"_", word)
        if len(snake) > 1:
            words.extend(snake)
    return [word.lower() for word in words if word.lower() not in STOP_WORDS]
