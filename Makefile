ARGS= index -max_chunk_size 2000
all: run

run:
	uv run python3 -m src  $(ARGS)

install:
	uv sync

debug:
	uv run python3 -m pdb -m src $(ARGS)

lint:
	uv run flake8 . && mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
clean:
	rm -rf .mypy_cache
	rm -rf src/__pycache__
	rm -rf src/.mypy_cache
	rm -rf src/indexing/.mypy_cache
	rm -rf src/search/.mypy_cache
	rm -rf src/indexing/__pycache__
	rm -rf src/search/__pycache__
	rm -rf .python-version
