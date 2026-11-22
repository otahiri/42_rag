ARGS= index -max_chunk_size 2000
all: run

run:
	uv run python3 -m src  $(ARGS)

install:
	uv sync

run_all: 
	uv run python3 -m src search_dataset -dataset_path data/datasets/public/UnansweredQuestions/dataset_docs_public.json -k 10 -save_directory data/test 
	./moulinette evaluate_student_search_results data/test/dataset_docs_public.json data/datasets/public/AnsweredQuestions/dataset_docs_public.json
	uv run python3 -m src search_dataset -dataset_path data/datasets/public/UnansweredQuestions/dataset_code_public.json -k 10 -save_directory data/test 
	./moulinette evaluate_student_search_results data/test/dataset_code_public.json data/datasets/public/AnsweredQuestions/dataset_code_public.json
	uv run python3 -m src search_dataset -dataset_path data/datasets/private/UnansweredQuestions/dataset_docs_private.json -k 10 -save_directory data/test 
	./moulinette evaluate_student_search_results data/test/dataset_docs_private.json data/datasets/private/AnsweredQuestions/dataset_docs_private.json
	uv run python3 -m src search_dataset -dataset_path data/datasets/private/UnansweredQuestions/dataset_code_private.json -k 10 -save_directory data/test
	./moulinette evaluate_student_search_results data/test/dataset_code_private.json data/datasets/private/AnsweredQuestions/dataset_code_private.json
