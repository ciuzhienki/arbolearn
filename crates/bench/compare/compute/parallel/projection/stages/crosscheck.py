"""Check every unseen extension and coordinate in the Rust small-menu matrix."""

import math
import os
import subprocess
import sys
from fractions import Fraction
from itertools import permutations
from pathlib import Path

from exact import factor, samples, sequence


def integers(field):
    return tuple(map(int, field.split(",")))


def compare(binary):
    run = subprocess.run(
        [binary, "conditional_increments", "--test-threads=1", "--nocapture"],
        capture_output=True,
        text=True,
        env={**os.environ, "ARBOLEARN_STAGES_ORACLE": "1"},
        check=False,
    )
    if run.returncode:
        raise RuntimeError(run.stdout + run.stderr)
    covered = set()
    cases = set()
    errors = []
    relative = []
    zeroed = []
    scaled = []
    for line in run.stdout.splitlines():
        if not line.startswith("STAGES "):
            continue
        _, low, high, counts, multipliers, indices, values = line.split()
        prior = integers(counts)
        order = integers(indices)
        m = integers(multipliers)
        case = prior, int(low), int(high), m
        key = case, order
        if key in covered:
            raise ValueError(f"double entry for {key}")
        cases.add(case)
        covered.add(key)
        paid = {i: m[i] for i in order}
        mass, expected = sequence(*case[:3], 4, order, paid, split=True)
        condition = [Fraction(0)] * len(prior)
        for _, _, _, chance, r, t in samples(*case[:3], 4, order, paid):
            for a, weight in r.items():
                for b, prior_weight in t.items():
                    term = (
                        chance
                        * weight
                        * prior_weight
                        * abs(factor(m[a], m[b], case[2], False, True))
                    )
                    condition[a] += term
                    condition[b] += term
        if mass <= 0:
            raise ValueError("impossible order")
        for i, (got, want) in enumerate(
            zip(map(float, values.split(",")), expected, strict=True)
        ):
            error = abs(Fraction(got) - want)
            if (
                not math.isfinite(got)
                or error > Fraction(1, 10**11)
                or (got and i not in paid)
            ):
                raise ValueError(f"wrong increment for {key} at {i}")
            errors.append(error)
            if error * mass > condition[i] / 10**11 or got * want < 0:
                raise ValueError(
                    f"error relative to absolute pair sum at {key} slot {i}: {got} vs {float(want)}"
                )
            if condition[i]:
                scaled.append(float(error * mass / condition[i]))
            if want:
                if not got:
                    zeroed.append(float(abs(want)))
                else:
                    relative.append(float(error / abs(want)))
    all_orders = {
        (c, o)
        for c in cases
        for n in range(1, len(c[0]) + 1)
        for o in permutations(range(len(c[0])), n)
    }
    if covered != all_orders or len(covered) != 316 or len(cases) != 8:
        raise ValueError("incomplete order matrix")
    print(
        f"Stages checked {len(covered)} orders and {len(errors)} coordinates. Largest absolute error {float(max(errors)):.3g}, largest relative error on nonzero outputs {max(relative):.3g}, largest error relative to the absolute pair sum {max(scaled):.3g}. {len(zeroed)} nonzero coordinates rounded to zero, largest magnitude {max(zeroed, default=0.0):.3g}."
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
