"""Regenerate rational population means directly from the two cost functions."""

import hashlib
from fractions import Fraction as F
from pathlib import Path

from control import GAINS, WIDTHS, Split, first, summary

HERE = Path(__file__).resolve().parent


def verify(lock="inputs.sha256"):
    lines = (HERE / lock).read_text().splitlines()
    if not lines:
        raise ValueError("empty input list")
    for line in lines:
        digest, name = line.split("  ")
        if digest != hashlib.sha256((HERE / name).read_bytes()).hexdigest():
            raise ValueError(f"changed input {name}")


def matrix():
    yield "m", "b", "method", "optimal_cost", *Split._fields
    for m in WIDTHS:
        scores = [summary(m, b) for b in GAINS]
        for name in scores[0]:
            rows = []
            for b, cells in zip(GAINS, scores, strict=True):
                floor, extra, joint, play = cells[name]
                if min(cells[name]) < 0 or not (
                    floor <= joint <= floor + (1 + b * b) / (m * m)
                    and floor + extra <= joint + play
                    and floor <= (1 + 1 / (1 + b * b)) / (m * m)
                ):
                    raise ArithmeticError((m, b, name))
                rows.append((first(b) / 3, *cells[name]))
                yield m, b, name, *rows[-1]
            mean = tuple(sum(col) / 2 for col in zip(*rows, strict=True))
            if name in ("Blind", "Hold") and mean[1] + mean[2] < F(1, 108):
                raise ArithmeticError("first-step information bound")
            yield m, "both", name, *mean


if __name__ == "__main__":
    verify()
    for row in matrix():
        print(*row, sep="\t")
