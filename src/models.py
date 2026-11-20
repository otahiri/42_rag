import logging
from typing import Callable

for lib in ("sentence_transformers", "transformers", "httpx"):
    logging.getLogger(lib).setLevel(logging.ERROR)

logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)

LOGGER: dict[int, Callable] = {
    1: logging.info,
    2: logging.warning,
    3: logging.error,
}


class BaseError(Exception):
    def __init__(self, msg: str) -> None:
        self.msg = msg

    def __call__(self) -> None:
        LOGGER[3](self.msg)


class ArgError(BaseError):
    def __init__(self, msg: str) -> None:
        super().__init__(msg)
