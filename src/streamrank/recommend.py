"""Recommend videos for a user with the saved two-tower model.

Run with: python -m streamrank.recommend USER_ID
"""

import sys

from streamrank.checks import connect
from streamrank.evaluate import MODEL_PATH
from streamrank.two_tower import VectorModel


def recommend(user_id: int, k: int = 10) -> list[int]:
    """The k best videos the user has not already been shown in the training logs."""
    seen = connect().execute(
        "SELECT DISTINCT video_id FROM log_standard_early WHERE user_id = ?", [user_id]
    ).fetchnumpy()["video_id"]
    return VectorModel.load(MODEL_PATH).recommend(user_id, k, exclude=seen)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("Usage: python -m streamrank.recommend USER_ID")
    print(recommend(int(sys.argv[1])))
