from pathlib import Path
from uuid import uuid4

from src import CorpusError
from src import MinimalSource
import re
from tree_sitter import Node, Parser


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
        end_idx = min(i + max_chunk_size, len(source_text))
        id = str(uuid4())
        chunks[id] = MinimalSource(
            first_character_index=i,
            last_character_index=i + max_chunk_size,
            file_path=file_path,
            terms=tokenize(" ".join([source_text[i:end_idx], file_path])),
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
                    source_code[node.start_byte : node.end_byte].decode(
                        errors="ignore"
                    )
                ),
            )
        }
    children = node.children
    if not children:
        return sliding_window(
            max_chunk_size,
            file_path,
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
                last_idx = buffer[-1].start_byte
                chunks[str(uuid4())] = MinimalSource(
                    file_path=file_path,
                    first_character_index=first_idx,
                    last_character_index=last_idx,
                    terms=tokenize(
                        source_code[first_idx:last_idx].decode(errors="ignore")
                    ),
                )
                buffer = []

            buffer.append(child)

    if buffer:
        new_len = child.end_byte - buffer[0].start_byte
        if new_len > max_chunk_size:
            first_idx = buffer[0].start_byte
            last_idx = buffer[-1].start_byte
            chunks[str(uuid4())] = MinimalSource(
                file_path=file_path,
                first_character_index=first_idx,
                last_character_index=last_idx,
                terms=tokenize(
                    source_code[first_idx:last_idx].decode(errors="ignore")
                ),
            )

    return chunks


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text)
    valid_acr = []
    for word in words:
        acr = re.split(r"(?=[A-Z])(?<=[A-Z][a-z])", word)
        if len(acr) > 1:
            valid_acr.extend(acr)
        snake = re.split(r"_", word)
        if len(snake) > 1:
            valid_acr.extend(acr)
    words.extend(valid_acr)
    return words
