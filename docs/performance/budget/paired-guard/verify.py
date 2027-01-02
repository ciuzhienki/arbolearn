"""Independently replay positive outcome counts and the forced chains."""

import argparse
import sys
from collections import Counter
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leaf-cross"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "bench/compare/budget"))

from leaf_audit import contract_samples, grid_slots
from paired_guard import HERE, METHODS, TASKS, analyze, archive, historical, require


def supports(seed, task):
    states, width, _, _ = TASKS[task]
    slots = grid_slots(seed, task)
    counts = {}
    for i, edge in enumerate(product(sorted(states), range(width))):
        # Two slots can lead to the same successor and still cost two reads.
        a, b = (set(slots[m][i * 16 : (i + 1) * 16]) for m in "AB")
        counts[edge] = len(a), len(b), len(a | b)
    return counts


def attainable(rows, slots, a, b):
    # The log reports the sum of the two policy evaluations. Check that
    # some integer split of update and residual sweeps explains both counts.
    if a == b:
        return slots == a * rows and 2 <= rows <= 2050
    x, rem = divmod(slots - b * rows, a - b)
    return rem == 0 and 1 <= x <= 1025 and 1 <= rows - x <= 1025


def check_grid(r, counts):
    # Columns of a count triple are A, B and their pooled support.
    require(sum(t[2] for t in counts.values()) == r.prior_slots, "wrong pooled support")
    if r.source != "AB":
        other = int(r.source == "A")
        slots = sum(t[other] for t in counts.values())
        require(
            r.critic_slots == slots * (r.critic_rows // r.prior_rows),
            "wrong critic support",
        )
    d = r.changed
    if not d:
        return
    short, changed = [], []
    for s, (old, new) in enumerate(zip(r.short_moves, r.long_moves, strict=True)):
        if old == "x":
            continue
        short.append(counts[s, int(old)])
        if old != new:
            changed.extend((short[-1], counts[s, int(new)]))
    a, b, ab = map(sum, zip(*short, strict=True))
    da, db, dab = map(sum, zip(*changed, strict=True))
    pooled = (r.pooled_rows - 2 * d) // len(short)
    pair = (r.pair_rows - 4 * d) // len(short)
    robust = (r.robust_rows - 16 * d) // (2 * len(short))
    require(r.pooled_slots == pooled * ab + dab, "wrong pooled work")
    require(attainable(pair, r.pair_slots - da - db, a, b), "wrong pair work")
    require(r.robust_slots == robust * (a + b) + 4 * (da + db), "wrong robust work")


def decisions(old, new):
    # Contract values are positive multiples of success counts. In the
    # robust family the two contracts can use opposite extremes forever.
    return {
        "pooled": sum(new) > sum(old),
        "pair": all(n > s for s, n in zip(old, new, strict=True)),
        "robust": min(new) > max(old),
    }


def check_contracts(group, rates, counts):
    pairs = list(zip(counts["A"], counts["B"], strict=True))
    best = max(range(8), key=lambda i: sum(pairs[i]))
    selected = int(group["AB"].one_moves[0])
    require(sum(pairs[best]) == sum(pairs[selected]), "suboptimal AB one-step choice")
    for r in group.values():
        short, long = int(r.short_moves[0]), int(r.long_moves[0])
        for method, switch in decisions(pairs[short], pairs[long]).items():
            actual = int(getattr(r, method + "_moves")[0])
            require(actual == (long if switch else short), f"wrong {method} decision")
        for method in METHODS:
            action = int(getattr(r, method + "_moves")[0])
            require(
                abs(getattr(r, method + "_j") - 9 * rates[action]) < 1e-12,
                "incorrect payment",
            )
    return int(selected != best)


def verify(group, seen):
    seed, task = group["AB"].seed, group["AB"].task
    if task == "Contracts":
        seen["nonfirst_ties"] += check_contracts(group, *contract_samples(seed))
    else:
        counts = supports(seed, task)
        for r in group.values():
            check_grid(r, counts)
    seen[task] += 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("history", type=Path)
    cli.add_argument("results", type=Path)
    args = cli.parse_args()
    seen = Counter()
    with args.results.open(encoding="utf-8", newline="") as f:
        tables = analyze(f, historical(args.history), lambda group: verify(group, seen))
    archive("cases", tables["cases"], False, folder=HERE)
    print(dict(seen))


if __name__ == "__main__":
    main()
