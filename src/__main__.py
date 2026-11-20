from fire import Fire
from .models import ArgError, BaseError


def parse_args() -> None:
    print("hello world")
    raise ArgError("this is an error")


if __name__ == "__main__":
    try:
        parse_args()
    except BaseError as error:
        error()

    except Exception as error:

