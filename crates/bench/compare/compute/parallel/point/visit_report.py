"""Recalculate simultaneous visit bounds from separate-program integer durations."""

import argparse
import hashlib
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

import deploy
from jobs import TASKS, require

KEYS = {
    "a": "ecc7dec6ce631618877fdd8e7f94b703bdafee10c53239d77da1fbccf58ef637",
    "b": "6df36f0c47566656398396ada85068136da1ffad18ee18b45f3f39a5c341f63c",
}
BACKENDS = {"arm": "hw1/records", "cpu": "x86", "gpu": "cuda"}


def estimate(rows):
    ratios = [Fraction(int(y * 4), int(x * 4)) for x, y in rows]
    return float(math.prod(ratios)) ** (1 / len(ratios))


def audit(root, backend, panel, key):
    folder = root / BACKENDS[backend] / panel
    cuda = backend == "gpu"
    pooled = deploy.report(folder, key, cuda, fresh=True)
    scores = defaultdict(list)
    cells = defaultdict(list)
    words = {}
    for group, _, lines in deploy.blocks(key, fresh=True):
        old, new = (
            deploy.batch(folder, f"{group:02}-{arm}", lines, cuda)
            for arm in deploy.ARMS
        )
        require(old[0] == new[0], "unmatched arms")
        words.update({k: v[:2] for k, v in old[0].items()})
        data = defaultdict(list)
        for label, row in old[1].items():
            shape = label.split("-")[-1]
            for task in TASKS:
                x, y = row[task], new[1][label][task]
                cells[shape, task].append((y / x, (y - x) / 1000))
                data["all"].append((x, y))
                if task != "soft":
                    data["point"].append((x, y))
                if task == "value":
                    data["value"].append((x, y))
                    if shape == "wide":
                        data["wide"].append((x, y))
        for name, pairs in data.items():
            value = estimate(pairs)
            scores[name].append(value)
            if name in pooled:
                require(
                    math.isclose(value, pooled[name][group], rel_tol=1e-12),
                    "independent product check",
                )
    passed = True
    for name, rows in scores.items():
        require(len(rows) == 12, "incomplete process pairs")
        med = median(rows)
        diff = abs(median(rows[::2]) - median(rows[1::2]))
        print(
            "range",
            backend,
            panel,
            name,
            *(f"{v:.6f}" for v in (med, min(rows), max(rows), diff)),
        )
        if name in ("point", "all"):
            passed &= med < 0.95 and max(rows) < 1.05
        elif backend == "arm":
            passed &= med < 1 and max(rows) < 1.05
        if diff > 0.10:
            print("inspect launch order", name, diff)
    flagged = []
    for cell, ratios in sorted(cells.items()):
        ratio, extra = (median(a) for a in zip(*ratios, strict=True))
        if ratio > 1.1 and extra > 5:
            flagged.append(cell)
            print("inspect cell", cell, ratio, extra)
    print("limits", backend, panel, passed)
    return words, set(flagged), passed


def review(root, backends, *, fresh=False):
    results = {}
    for backend in backends:
        flags = []
        for panel, digest in KEYS.items():
            key = (root / f"{panel}.key").read_bytes()
            require(
                len(key) == 32 and (fresh or hashlib.sha256(key).hexdigest() == digest),
                "unregistered key",
            )
            words, bad, passed = audit(root, backend, panel, key)
            flags.append(bad)
            ref = results.setdefault(panel, words)
            require(ref.keys() == words.keys(), "incomplete cross-backend coverage")
            diffs = Counter(
                task for (case, task), word in words.items() if word != ref[case, task]
            )
            print("differences from", backends[0], backend, panel, dict(diffs))
            print(
                "total public words",
                sum(v[0] for v in words.values()),
                "passed",
                passed,
            )
        print("repeated harms", backend, sorted(set.intersection(*flags)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--backend", choices=BACKENDS, nargs="+", default=list(BACKENDS))
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    review(args.root, args.backend, fresh=args.fresh)
