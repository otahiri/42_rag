ARGS= index -max_chunk_size 2000
all: run

run:
	uv run python3 -m src 

install:
	uv sync
