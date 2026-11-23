"""Command-line entry point for the RAG application."""

from fire import Fire
import sys

from src.cli import CLIWrapper
from src import ArgError, BaseError
import logging


logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)


def parse_args() -> None:
    """Validate command-line arguments before invoking Python Fire.

    Raises:
        ArgError: If the command is unknown or interactive mode is requested.
    """
    if len(sys.argv) < 2:
        return
    valid_funcs = [
        "index",
        "search",
        "search_dataset",
        "answer",
        "answer_dataset",
        "evaluate",
        "run_api"
    ]
    if not sys.argv[1] in valid_funcs:
        raise ArgError("invalid command")
    if "--i" in sys.argv or "--interactive" in sys.argv:
        raise ArgError("interactive mode is disabled")


def main() -> None:
    """main entry point"""
    try:
        parse_args()
        Fire(CLIWrapper())
    except BaseError as error:
        error()
        exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        logging.error(error)
        exit(1)
