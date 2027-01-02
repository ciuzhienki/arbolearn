"""Check all paired blocks in a synthetic two-model forward screen."""

import csv
import sys
from pathlib import Path
from statistics import median

LETTERS = "ACSBIPU"
MAIN = ("cliff", "lake", "inventory")
ALL = MAIN + tuple(m + "_distinct" for m in MAIN) + ("lake_single", "braking")


def load(path):
    times = {case: [] for case in ALL}
    with path.open("r", encoding="ascii", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        assert next(rows) == ["block", "case", "order", "eval", "elapsed_ns"]
        for block in range(14):
            i = block % 7
            order = LETTERS[i:] + LETTERS[:i]
            if block >= 7:
                order = order[::-1]
            for offset in range(len(ALL)):
                case = ALL[(offset + block) % len(ALL)]
                d = {}
                for j, letter in enumerate(order):
                    row = next(rows)
                    assert row[:-1] == [str(block), case, str(j), letter]
                    assert row[-1].isdigit() and int(row[-1]) > 0
                    d[letter] = int(row[-1])
                times[case].append(d)
        assert next(rows, None) is None
    return times


def ratio(blocks, x, y, x_first=None):
    r = [
        d[x] / d[y]
        for d in blocks
        if x_first is None or (tuple(d).index(x) < tuple(d).index(y)) == x_first
    ]
    assert len(r) == (14 if x_first is None else 7)
    return median(r)


def stable(blocks):
    return 1 / 1.05 <= ratio(blocks, "A", "B") <= 1.05


def gate(case, times, m):
    b = times[case]
    c = times[case + "_distinct"]
    return {
        "old": stable(b),
        "A": ratio(b, "A", m) > 1.10,
        "B": ratio(b, "B", m) > 1.10,
        "first": ratio(b, "A", m, True) > 1.05,
        "last": ratio(b, "A", m, False) > 1.05,
        "distinct_old": stable(c),
        "distinct": ratio(c, "A", m) >= 1 / 1.05,
    }


def report(times):
    print(
        "case\tmethod\tus_pair\tA_over_M\tB_over_M\tA_first\tA_last\tfail\tfraction_5pct"
    )
    passed = dict.fromkeys("CSP", 0)
    for case, blocks in times.items():
        for m in "ABICSPU":
            a = ratio(blocks, "A", m)
            b = ratio(blocks, "B", m)
            us = median(row[m] for row in blocks) / 48000
            first, last = "-", "-"
            if m in "CSP":
                first, last = [
                    f"{ratio(blocks, 'A', m, flag):.5f}" for flag in (True, False)
                ]
            result = "-"
            if case in MAIN and m in "CSP":
                failed = [k for k, v in gate(case, times, m).items() if not v]
                result = ",".join(failed) or "open"
                passed[m] += not failed
            share = f"{(1 - 1 / 1.05) / (1 - 1 / a):.5f}" if a > 1 else "-"
            print(
                case,
                m,
                f"{us:.5f}",
                f"{a:.5f}",
                f"{b:.5f}",
                first,
                last,
                result,
                share,
                sep="\t",
            )
    for m, n in passed.items():
        print(f"{m} openings {n}/3, pass={n >= 2}", file=sys.stderr)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without optimization.")
    report(load(Path(sys.argv[1])))
