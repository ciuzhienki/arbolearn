# usage: python3 -BS screen.py
"""Select actual singleton and two-feature suffixes before training."""

import sys
from collections import Counter
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from window import model

BASE = 4_200_100_000_000
N = 8


def classify(seed):
    if model.dimensions(seed, "mix")[0] != 4:
        return 0
    views = []
    for batch in islice(model.batches(seed, "mix"), 32):
        current, _, future, _ = zip(*batch, strict=True)
        views.append(set(current + future))
    if len(set.union(*views[:2])) > 4 or len(set.union(*views)) < 2:
        return 0
    return len(views[-1])


def screen():
    selected = []
    counts = Counter()
    for seed in range(BASE, BASE + 100_000):
        n = classify(seed)
        counts[n] += 1
        if n in (1, 2) and counts[n] <= N:
            selected.append(seed)
        if counts[1] == N:
            model.require(len(selected) == 2 * N, "missing controls")
            return "".join(f"{s}\n" for s in selected), counts
    raise ValueError("insufficient singleton cases")


if __name__ == "__main__":
    data, tally = screen()
    print(data, end="")
    print(
        f"examined {sum(tally.values())}, suffix counts {sorted(tally.items())}",
        file=sys.stderr,
    )
