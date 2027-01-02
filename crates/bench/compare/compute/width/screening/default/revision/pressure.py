"""Summarize the synthetic omissions and all duplicate controls."""
# usage: python3 -BS pressure.py FILE

import sys
from collections import defaultdict
from fractions import Fraction
from statistics import median


def rates(layout, values):
    def paired(a):
        i = layout.index(a)
        return values[i] + values[7 - i]

    c = paired("c")
    return (
        Fraction(2 * c, paired("a") + paired("e")),
        Fraction(c, paired("d")),
        Fraction(paired("e"), paired("a")),
    )


def main(path):
    samples = defaultdict(list)
    with open(path) as records:
        for row in records:
            k, f, local, unequal, n, layout, *data = row.split()
            if len(data) != 8 or layout not in ("acde", "cdea", "deac"):
                raise ValueError("layout")
            samples[int(k), int(f), local, unequal, int(n)].append(
                rates(layout, list(map(int, data)))
            )
    if len(samples) != 128 or any(len(v) != 3 for v in samples.values()):
        raise ValueError("incomplete grid")
    output = defaultdict(list)
    for (_, f, local, _, n), group in samples.items():
        cell = [median(v) for v in zip(*group, strict=True)]
        output[local, n].append((f, cell))
    for key, rows in sorted(output.items()):
        print(*key, len(rows), end=" ")
        for index in range(3):
            v = [times[index] for _, times in rows]
            print(
                round(float(median(v)), 4),
                round(float(max(v)), 4),
                sum(x >= Fraction(11, 10) for x in v),
                end=" ",
            )
        print()
    for level in (1, 2, 4):
        print("target", level)
        for (local, n), rows in sorted(output.items()):
            selected = [
                max(times[:2])
                for f, times in rows
                if 2 * n >= 128 * (level + (f if local == "true" else 0))
            ]
            if selected:
                print(
                    local,
                    n,
                    len(selected),
                    round(float(median(selected)), 5),
                    round(float(max(selected)), 5),
                )


if __name__ == "__main__":
    main(sys.argv[1])
