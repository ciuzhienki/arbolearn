"""Compare the Rust sampler's branch masses to the uncompressed ticket chain."""

import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from discovery.tickets import sequence
from oracle.skeletons import raw

CASES = (
    ((1,), 1, 3, (2,)),
    ((1, 1), 1, 3, (2, 1)),
    ((2, 1), 2, 4, (3, 4)),
    ((1, 1, 1), 1, 3, (1, 2, 3)),
    ((1, 2, 1), 1, 3, (2, 2, 2)),
    ((2, 1), 2, 4, (3, 4)),
    ((1, 2), 2, 3, (3, 2)),
)


def compare(binary):
    run = subprocess.run(
        [binary, "--test-threads=1", "--nocapture"],
        check=False,
        text=True,
        capture_output=True,
    )
    if run.returncode:
        raise RuntimeError(run.stdout + run.stderr)
    output = run.stdout
    words = defaultdict(Fraction)
    winners = defaultdict(Fraction)
    values = set()
    errors = []
    for line in output.splitlines():
        if line.startswith("VALUE "):
            _, low, high, prior, m, key, value = line.split()
            p = tuple(map(int, prior.split(",")))
            order = tuple(map(int, key))
            multipliers = tuple(map(int, m.split(",")))
            q = (-1, Fraction(1, 4), 1, Fraction(-1, 2))
            paid = {i: (multipliers[i], q[i]) for i in order}
            row = p, int(low), int(high), 4, order
            _, _, expected = sequence(*row, paid)
            values.add(row)
            error = abs(Fraction(float(value)) - expected)
            if error > Fraction(1, 10**11):
                raise ValueError(f"conditional payoff disagreement for {row}")
            errors.append(error)
            continue
        if not line.startswith("LAW "):
            print(line)
            continue
        _, case, key, slot, count, denominator = line.split()
        row = (int(case), tuple(map(int, key)))
        mass = Fraction(int(count), int(denominator))
        if slot == "-":
            words[row] += mass
        else:
            winners[row, int(slot)] += mass
    if len(values) != 271 or len(errors) != len(values):
        raise ValueError("incomplete value matrix")
    print(
        f"Verified {len(values)} values, worst absolute error {float(max(errors)):.3g}"
    )
    expected = {}
    for case, inputs in enumerate(CASES):
        for word, joint in raw(*inputs).items():
            row = case, word
            if words[row] != sum(joint):
                raise ValueError(f"wrong word mass for {row}")
            for i, probability in enumerate(joint):
                expected[row, i] = probability
    actual = {key: words[key[0]] * p for key, p in winners.items()}
    for key, mass in expected.items():
        if actual.pop(key, 0) != mass:
            raise ValueError(f"wrong joint mass for {key}")
    if actual or sum(words.values()) != len(CASES):
        raise ValueError("unexpected endpoint or winner")
    print(f"Verified {len(words)} words and {len(expected)} joint masses")


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve())
