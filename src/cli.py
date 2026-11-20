# from pathlib import Path

from src.indexing import Corpus
class CLIWrapper:
    def __init__(self) -> None:
        self.corpus: Corpus

    def index(self, max_chunk_size: int):
        self.corpus = Corpus(max_chunk_size=max_chunk_size, rebuild=True)
        for chunk in self.corpus.chunks.values():
            chunk_len = chunk.last_character_index - chunk.first_character_index
            if 0 >= chunk_len > 2000:
                print(chunk.file_path , "==>", chunk_len)
        # save_dir = Path("data/cache/corpus.json")


    def search(self, query: str, k: int):
        print(query, k)

    def search_dataset(self, dataset_path: str, k: int, save_directory: str):
        print(dataset_path, k, save_directory)

    def answer(self, query: str, k: int):
        print(query, k)

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ):
        print(student_search_results_path, save_directory)

    def evaluate(self, student_search_results_path: str, dataset_path: str):
        print(student_search_results_path, dataset_path)
