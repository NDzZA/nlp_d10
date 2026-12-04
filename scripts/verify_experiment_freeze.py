"""Verify the committed pre-Test experiment freeze without API calls."""

from nlp_final.freeze import FREEZE_PATH, verify_freeze
from nlp_final.io import read_json


def main() -> None:
    verify_freeze()
    freeze = read_json(FREEZE_PATH)
    print(f"Verified experiment freeze: {freeze['freeze_id']}")
    print("Split sizes: smoke=20, dev=180, test=600")
    print("Selected baseline: Top-K 10; Test status: not run")


if __name__ == "__main__":
    main()
