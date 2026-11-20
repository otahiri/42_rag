from fire import Fire
import sys

from src import CLIWrapper
from src import ArgError, BaseError
import logging

for lib in ("sentence_transformers", "transformers", "httpx"):
    logging.getLogger(lib).setLevel(logging.ERROR)

logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)


def parse_args() -> None:
    if len(sys.argv) < 2:
        return
    valid_funcs = [
        "index",
        "search",
        "search_dataset",
        "answer",
        "answer_dataset",
        "evaluate",
    ]
    if not sys.argv[1] in valid_funcs:
        raise ArgError("invalid command")
    if "--i" in sys.argv or "--interactive" in sys.argv:
        raise ArgError("interactive mode is disabled")


if __name__ == "__main__":
    try:
        parse_args()
        Fire(CLIWrapper())
    except BaseError as error:
        error()

    # except Exception as error:
    #     logging.log(logging.ERROR, error)
