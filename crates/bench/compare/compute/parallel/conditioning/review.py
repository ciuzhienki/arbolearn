"""Replay the frozen agreement table using the original order of additions."""

import runpy
from pathlib import Path

import positive


def original_sum(values):
    """Match the left-to-right sums used to build the Python 3.11 reference."""
    total = 0
    for x in values:
        total += x
    return total


if __name__ == "__main__":
    # Only this subset reference uses Python float sum. Preserve every acceptance threshold and compare all historical cells literally.
    positive.sum = original_sum
    runpy.run_path(str(Path(__file__).with_name("study.py")), run_name="__main__")
