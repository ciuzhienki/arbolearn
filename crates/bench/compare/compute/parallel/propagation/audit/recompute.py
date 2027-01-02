"""Independent audit of the frozen CUDA timing comparisons. Read records only after collection."""

import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from statistics import median

PRIMARY = ("island", "shift", "sparse")
SIGNALS = ("dense", "flat", *PRIMARY, "tail")
MODES = ("resident", "warm", "upload")
NULLS = (F(1), F(17, 20))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def cases(lines):
    expected = {
        f"{p}{j}-{signal}-{precision}"
        for p, j, signal, precision in product("ab", range(8), SIGNALS, range(2))
    }
    expected.update(f"{p}{j}-zero-0" for p, j in product("ab", range(2)))
    starts = {}
    for line in lines:
        name, _, _, _, _, signal, _, _, precision, first = line.split("\t")
        check(name in expected and name not in starts, f"unexpected case {name}")
        check(name.endswith(f"-{signal}-{precision}") and first in ("0", "1"), name)
        starts[name] = int(first)
    check(expected == starts.keys(), "incomplete factorial or zero controls")
    return starts


def parse(lines, starts, rounds):
    """Require complete balanced cases. Preserve paired ratios as exact fractions."""
    work, serial, pairs = {}, set(), defaultdict(dict)
    for line in lines:
        tag, name, *items = line.split("\t")
        check(name in starts, f"unexpected case {name}")
        if tag == "work":
            check(name not in work and len(items) == 12, f"invalid work {name}")
            work[name] = items
        elif tag == "serial":
            r, gpu, host, gap = items
            key = name, int(r)
            check(key not in serial and 1 <= int(r) <= 3, f"invalid serial {key}")
            check(min(int(gpu), int(host)) > 0 and 0 <= float(gap) < 1e-10, name)
            serial.add(key)
        elif tag == "pair":
            r, pos, mode, first, old, new = items
            r, pos, first, old, new = map(int, (r, pos, first, old, new))
            block = pairs[name, mode]
            check(1 <= r <= rounds and r not in block and min(old, new) > 0, line)
            check(0 <= pos < 3 and MODES[(r + pos) % 3] == mode, line)
            check(first == (starts[name] + r + pos) % 2, line)
            block[r] = first, F(new, old)
        else:
            raise ValueError(f"unexpected row {tag}")
    check(
        starts.keys() == work.keys() and len(serial) == len(starts) * 3,
        "missing controls",
    )
    values = {}
    for key in product(starts, MODES):
        block = pairs[key]
        split = [[x for arm, x in block.values() if arm == a] for a in range(2)]
        check(all(2 * len(row) == rounds for row in split), f"incomplete pair {key}")
        values[key] = median(split[0] + split[1]), median(split[0]), median(split[1])
    return values, work


def signs(groups):
    """Enumerate signs on equal-size families. Count ties exactly on the ratio scale."""
    check(
        len(groups) == 8 and len({len(g) for g in groups}) == 1 and groups[0],
        "expected eight balanced families",
    )
    size = len(groups[0])
    logs = [math.fsum(math.log(x) for x in row) / size for row in groups]
    products = [math.prod(row) for row in groups]
    counts = [0, 0]
    crossings = []
    for pattern in product((1, -1), repeat=8):
        neg = [j for j, sign in enumerate(pattern) if sign == -1]
        # A flip lowers the sum or ties when the centered logs it reverses sum to zero or more.
        ratio = math.prod((products[j] for j in neg), start=F(1))
        for t, null in enumerate(NULLS):
            counts[t] += ratio >= null ** (size * len(neg))
        if neg:
            crossings.append(math.fsum(logs[j] for j in neg) / len(neg))
    # Each tail needs seven of 256 assignments to exceed 0.025. One always ties, leaving six crossings.
    crossings.sort()
    interval = [math.exp(crossings[i]) for i in (5, -6)]
    return logs, interval, counts


def geometric(values):
    return math.exp(math.fsum(math.log(v) for v in values) / len(values))


def summary(ratios, limit=None):
    families = [[] for _ in range(8)]
    for name, value in ratios.items():
        families[int(name[1])].append(value)
    logs, bounds, counts = signs(families)
    worst = max(ratios, key=ratios.get)
    row = {
        "n": len(ratios),
        "median": float(median(ratios.values())),
        "geometric": math.exp(math.fsum(logs) / 8),
        "interval95": bounds,
        "worst": [worst, float(ratios[worst])],
    }
    if limit is None:
        row["family_logs"] = logs
        row["tests"] = {
            str(float(null)): {"count": n, "p": n / 256, "adjusted": min(1, n / 128)}
            for null, n in zip(NULLS, counts, strict=True)
        }
    else:
        row["limit"] = float(limit)
        row["point_pass"] = math.prod(ratios.values()) <= limit ** len(ratios)
    return row


def analyze(data, precision):
    def select(signals, mode="resident", arm=0):
        return {
            name: ratios[arm]
            for (name, m), ratios in data.items()
            if m == mode
            and name.endswith(f"-{precision}")
            and name.split("-")[1] in signals
        }

    main = select(PRIMARY)
    panels = {
        p: median(x for case, x in main.items() if case.startswith(p)) for p in "ab"
    }
    upload = median(select(PRIMARY, "upload").values())
    row = summary(main)
    row["panels"] = {p: float(x) for p, x in panels.items()}
    row["upload_median"] = float(upload)
    row["primary_pass"] = (
        max(panels.values()) <= F(17, 20)
        and upload < 1
        and row["tests"]["1.0"]["adjusted"] <= 0.05
    )
    row["first"] = {
        key: geometric(select(PRIMARY, arm=j).values())
        for j, key in enumerate(("previous", "local"), 1)
    }
    row["signals"] = {s: summary(select((s,)), F(1)) for s in PRIMARY}
    row["controls"] = {
        "dense": summary(select(("dense",)), F(21, 20)),
        "flat": summary(select(("flat",)), F(21, 20)),
        "dense_flat": summary(select(("dense", "flat")), F(21, 20)),
        "warm": summary(select(SIGNALS, "warm"), F(21, 20)),
        "tail": summary(select(("tail",)), F(11, 10)),
    }
    return row


def audit(records):
    def lines(name):
        return (records / name).read_text(encoding="ascii").splitlines()

    meta = json.loads((records / "run.json").read_text())
    check(meta["rounds"] == 12 and meta["main_ns"] > 0, "invalid run")
    starts = cases(lines("cases.tsv"))
    data, work = parse(lines("main.tsv"), starts, 12)
    result = {str(p): analyze(data, p) for p in (0, 1)}
    result["zero"] = {
        name: {m: float(data[name, m][0]) for m in MODES}
        for name in starts
        if "-zero-" in name
    }
    repeat = {name: starts[name] for (name, _), x in data.items() if x[0] > F(5, 4)}
    result["diagnostic"] = {}
    if repeat:
        extra, later = parse(lines("diagnostic.tsv"), repeat, 24)
        for name in repeat:
            check(work[name] == later[name], f"changed case in repeat {name}")
            result["diagnostic"][name] = {
                m: [float(data[name, m][0]), float(extra[name, m][0])] for m in MODES
            }
    else:
        check(not (records / "diagnostic.tsv").exists(), "unexpected repeat")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    print(
        json.dumps(
            audit(parser.parse_args().records),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
