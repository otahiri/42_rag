*This project has been created as part of the 42 curriculum by otahiri-*

# 42 RAG

## Description

42 RAG is a local retrieval-augmented generation system for a code and documentation corpus. It indexes files from `data/raw/`, retrieves the most relevant source spans for a question, provides those spans as context to a local language model, and generates a grounded answer.

The pipeline has four stages:

1. **Indexing:** Read Python, Markdown, and text files, split them into source chunks, and build persistent lexical and optional semantic indexes.
2. **Retrieval:** Match a question against the index using BM25-style lexical scoring, semantic vector search, or a hybrid of both.
3. **Augmentation:** Select the top-k source spans and keep only the context that fits within the model's token budget.
4. **Generation:** Send the question and retrieved context to `Qwen/Qwen3-0.6B` and return a natural-language answer.

The project exposes all mandatory operations through a Python Fire CLI and also provides a FastAPI HTTP API.

## System Architecture

```text
data/raw/
    |
    v
Python/Markdown/text chunking
    |
    +--> Corpus (BM25-style index) --> data/processed/corpus.json
    |
    +--> Chroma vector index --> data/chroma/
                                      |
                                      v
Query --> lexical, semantic, or hybrid retrieval --> top-k MinimalSource objects
                                                           |
                                                           v
                                                    Qwen/Qwen3-0.6B
                                                           |
                                                           v
                                                     JSON answer
```

The main components are:

- `src/indexing/corpus.py`: corpus loading, indexing, caching, term statistics, and incremental file refresh.
- `src/indexing/chunker.py`: Python syntax-aware chunking and Markdown/text sliding-window chunking.
- `src/search/lexical.py`: BM25-style term-frequency and inverse-document-frequency scoring.
- `src/search/semantic.py`: semantic search with a persistent Chroma vector collection.
- `src/search/hybrid.py`: reciprocal-rank fusion of lexical and semantic rankings.
- `src/answer.py`: context-window management and answer generation with Qwen.
- `src/cli.py`: Fire CLI commands and the FastAPI application.
- `src/models.py`: Pydantic models shared across the pipeline.

## Chunking Strategy

- Python files are parsed with Tree-sitter. Subtrees that fit within `--max_chunk_size` become chunks; larger subtrees are split recursively.
- Markdown and text files use a sliding window. The overlap is one third of the maximum chunk size.
- Each chunk stores its file path and exact character start/end offsets.
- The default maximum chunk size is `2000` characters, and its CLI range is bounded to `500-2000`.
- Chunk text is tokenized into lowercase words, with stop words and identifiers split for matching.

Using smaller chunks can improve source precision, while larger chunks can provide more context to the answer model.

## Retrieval Method

The default lexical retriever implements BM25-style ranking. It:

1. Tokenizes the query.
2. Finds corpus chunks containing at least one query term.
3. Scores matching terms using term frequency, corpus inverse document frequency, and document length normalization.
4. Returns the top-k chunks by score.

The optional hybrid retriever combines lexical and semantic rankings using reciprocal-rank fusion:

```text
score(chunk) = 1 / (60 + lexical_rank(chunk))
             + 1 / (60 + semantic_rank(chunk))
```

Missing rankings contribute zero for that method. The semantic index uses `all-MiniLM-L6-v2` embeddings stored in Chroma.

## Instructions

### Requirements

- Python 3.10 or later
- [`uv`](https://docs.astral.sh/uv/)
- Enough disk space and memory for the embedding and Qwen models
- A network connection the first time models and packages are downloaded

### Installation

From the repository root:

```bash
uv sync
```

The Makefile also provides the main project tasks:

```bash
make install
make run
make lint
make clean
```

## Data Layout

```text
data/
├── raw/
├── processed/
│   └── corpus.json
├── chroma/
├── datasets/
└── cache/
    └── search_cache.json
```

Place the corpus under `data/raw/` and the JSON question datasets under `data/datasets/`.

## Example Usage

### Build the index

```bash
uv run python -m src index --max_chunk_size 2000
```

Use the optional `--search_type hybrid` value to populate the semantic index as well:

```bash
uv run python -m src index --max_chunk_size 2000 --search_type hybrid
```

### Search one question

```bash
uv run python -m src search "How does FastAPI use Pydantic?" --k 5
```

Use the BM25 lexical search or hybrid search explicitly:

```bash
uv run python -m src search "How does FastAPI use Pydantic?" --k 5 --search_type lexical
uv run python -m src search "How does FastAPI use Pydantic?" --k 5 --search_type hybrid
```

### Generate one answer

```bash
uv run python -m src answer "How does FastAPI use Pydantic?" --k 5
```

### Search a complete dataset

Keep public and private dataset outputs in separate directories:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

The command writes a `StudentSearchResults` JSON file compatible with the subject output format.

### Generate answers for dataset results

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### Evaluate locally

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The official moulinette, not this command, is the grading authority for recall@k:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

### Run the HTTP API

```bash
uv run python -m src run_api
```

By default, Uvicorn listens on `http://127.0.0.1:8000`. The available POST endpoints are:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -F 'query=How does FastAPI use Pydantic?' \
  -F 'k=5' \
  -F 'search_type=hybrid'

curl -X POST http://127.0.0.1:8000/answer \
  -F 'query=How does FastAPI use Pydantic?' \
  -F 'k=5'
```

Interactive API documentation is available at `/docs`.

## Performance Analysis

The subject's acceptance targets are:

| Requirement | Target |
|---|---:|
| Indexing time | 5 minutes or less |
| Retrieval for 200 questions | 90 seconds or less |
| Recall@5, documentation questions | At least 80% |
| Recall@5, code questions | At least 50% |

No corpus or scored reference datasets are included in this checkout, so measured recall and indexing results cannot be reported here. To measure the project, run the indexed dataset and moulinette commands shown above, and keep results for the documentation and code datasets separate.

The implementation includes:

- incremental indexing for modified files;
- persistent corpus and search-result caches;
- progress bars for corpus indexing and dataset operations;
- vector index synchronization for changed chunks.

## Design Decisions

- Pydantic is used for every cross-stage data structure so malformed JSON and invalid result models are detected at validation boundaries.
- Source locations use character offsets rather than copied text, allowing the exact corpus file and span to be returned and validated.
- The lexical index is persisted as JSON for fast reuse and incremental updates.
- The system supports a lexical-only index for fast startup and an optional hybrid index for semantic coverage.
- Search results are cached by query, k, and search method. The cache is cleared when a new corpus index is built.
- Qwen context is filled only until the 32,768-token model context budget would be exceeded.

## Challenges

- **Lexical and semantic language mismatch:** documentation questions can paraphrase code concepts. Hybrid reciprocal-rank fusion adds semantic retrieval without replacing exact identifier matching.
- **Large corpora and incremental updates:** the corpus tracks file hashes and chunk ownership so unchanged files do not need to be rebuilt.
- **Source span validity:** every result retains the original file path and character offsets. This is important because the grader compares file paths exactly and evaluates overlap.
- **Large local models:** model loading is lazy to the answer stage.
- **Malformed or missing input:** CLI commands validate missing files, empty queries, invalid k values, cache JSON, and dataset structure before processing.

## Resources

- [BM25 / Okapi ranking](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Python Fire](https://github.com/google/python-fire)

AI assistance was used to help write this README.
