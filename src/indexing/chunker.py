"""File discovery, text chunking, and tokenization utilities."""

from pathlib import Path
from uuid import uuid4

from src import CorpusError
from src import MinimalSource
import re
from tree_sitter import Node, Parser

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "do",
    "does", "did", "for", "from", "has", "have", "he", "her", "hers", "him",
    "his", "i", "in", "is", "it", "its", "me", "mine", "my", "of", "on", "or",
    "our", "ours", "she", "that", "the", "their", "theirs", "them", "they",
    "this", "those", "to", "was", "we", "were", "will", "with", "you", "can",
    "could", "should", "would", "how", "what", "when", "where", "which", "who",
    "why", "about", "after", "before", "between", "through", "under", "above",
    "below", "up", "down", "out", "off", "over", "here", "there", "then",
    "than", "too", "very", "just", "only", "own", "same", "your", "yours",
    "self", "cls",
}


def get_files(lib_path: Path) -> list[Path]:
    """Find supported source files below a library directory.

    Args:
        lib_path: Root directory to search.

    Returns:
        Supported Python, Markdown, and text file paths.

    Raises:
        CorpusError: If the library directory does not exist.
    """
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
    """Chunk a Markdown or text file using sliding windows.

    Args:
        file_path: Path to the source file.
        max_chunk_size: Maximum character length of each chunk.

    Returns:
        Mapping of generated chunk IDs to source spans.
    """
    chunks = sliding_window(
        max_chunk_size, file_path.as_posix(), file_path.read_text()
    )
    return chunks


def chunk_python(
    file_path: Path, max_chunk_size: int, parser: Parser
) -> dict[str, MinimalSource]:
    """Chunk Python source using syntax-aware Tree-sitter boundaries.

    Args:
        file_path: Path to the Python source file.
        max_chunk_size: Maximum character length of each chunk.
        parser: Tree-sitter parser configured for Python.

    Returns:
        Mapping of generated chunk IDs to source spans.
    """
    tree = parser.parse(file_path.read_bytes())
    chunks = recurcive_tree_sitter(
        file_path.as_posix(),
        max_chunk_size,
        tree.root_node,
        file_path.read_bytes(),
    )
    return chunks


def sliding_window(
    max_chunk_size: int,
    file_path: str,
    source_text: str,
) -> dict[str, MinimalSource]:
    """Split text into overlapping fixed-size character windows.

    Args:
        max_chunk_size: Maximum character length of each window.
        file_path: Path associated with the source text.
        source_text: Full text to split.

    Returns:
        MinimalSource object
    """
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
                        file_path.split("/")[-1].split(".")[0],
                        source_text[i:end_idx],
                    ]
                )
            ),
        )

    return chunks


def recurcive_tree_sitter(
    file_path: str, max_chunk_size: int, node: Node, source_code: bytes
) -> dict[str, MinimalSource]:
    """Recursively divide a Tree-sitter subtree into size-bounded chunks.

    Args:
        file_path: Path associated with the source code.
        max_chunk_size: Maximum character length of each chunk.
        node: Current syntax tree node.
        source_code: Full source bytes.

    Returns:
        MinimalSource list containing all valid chunks
    """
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
                            file_path.split("/")[-1].split(".")[0],
                            source_code[
                                node.start_byte: node.end_byte
                            ].decode(errors="ignore"),
                        ]
                    )
                ),
            )
        }
    children = node.children
    if not children:
        return sliding_window_code(
            max_chunk_size, file_path, source_code, node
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
                                file_path.split("/")[-1].split(".")[0],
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
                        file_path.split("/")[-1].split(".")[0],
                        source_code[first_idx:last_idx].decode(
                            errors="ignore"
                        ),
                    ]
                )
            ),
        )

    return chunks


def sliding_window_code(
    max_chunk_size: int, file_path: str, source_code: bytes, node: Node
) -> dict[str, MinimalSource]:
    """Split code into overlapping fixed-size character windows.

    Args:
        max_chunk_size: Maximum character length of each window.
        file_path: Path associated with the source text.
        source_code: Full text to split.
        node: long code node

    Returns:
        MinimalSource object
    """
    chunks: dict[str, MinimalSource] = dict()
    overlap = max_chunk_size // 3
    for i in range(node.start_byte, node.end_byte, max_chunk_size - overlap):
        id = str(uuid4())
        end_idx = min(i + max_chunk_size, node.end_byte)
        chunks[id] = MinimalSource(
            first_character_index=i,
            last_character_index=end_idx,
            file_path=file_path,
            terms=tokenize(
                "\n".join(
                    [
                        file_path.split("/")[-1].split(".")[0],
                        source_code[i: i + max_chunk_size].decode(),
                    ]
                )
            ),
        )

    return chunks


def tokenize(text: str) -> list[str]:
    """Normalize text into lowercase, stop-word-free search terms.

    Args:
        text: Text to tokenize.

    Returns:
        Normalized words and identifier components.
    """
    words = re.findall(r"\w+", text)
    for word in words:
        acr = re.split(r"(?=[A-Z])(?<=[A-Z][a-z])", word)
        if len(acr) > 1:
            words.extend(acr)
        snake = re.split(r"_", word)
        if len(snake) > 1:
            words.extend(snake)
    return [word.lower() for word in words if word.lower() not in STOP_WORDS]
