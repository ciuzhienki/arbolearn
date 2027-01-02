"""Cross final Cliff readouts, account for reset returns, and replay a small packet."""

import argparse
import csv
import json
import math
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

from review import (
    FRESH,
    N,
    OLD,
    TOL,
    decode,
    records,
    require,
    transition,
    verify_choices,
)

SOURCES = tuple(map("".join, product("MC", repeat=3)))


def readout(root, sources):
    """Take visits, Q and final multiplier from the three named snapshots."""
    n, q, scale = (root[k] for k in sources)
    visits, values = n["visits"], q["q"]
    require(sorted(visits) == [16, 16, 48, 48], "unexpected Cliff quotas")
    # Both arms have the same maximum count, so the recorded multiplier applies.
    origin = max(values)
    scores = [
        math.log(p) + scale["play_scale"] * (v - origin)
        for p, v in zip(root["prior"], values, strict=True)
    ]
    a, b = (i for i, v in enumerate(visits) if v == max(visits))
    gap = abs(scores[a] - scores[b])
    require(gap > TOL, "ambiguous leader")
    high = max(scores)
    weights = [math.exp(s - high) for s in scores]
    total = math.fsum(weights)
    return a if scores[a] > scores[b] else b, gap, [w / total for w in weights]


def blocked(root, base, target):
    """Sufficient certificates against every nonnegative final scale."""
    prior, original = root["prior"], root[base]
    a, b = original["played"], root[target]["played"]
    if original["visits"][b] < max(original["visits"]):
        return "visits"
    if prior[a] > prior[b] and original["q"][a] >= original["q"][b]:
        return "dominated"
    return ""


def cross(root):
    results = {s: readout(root, s) for s in SOURCES}
    actions = {s: t[0] for s, t in results.items()}
    for arm in "MC":
        require(actions[arm * 3] == root[arm]["played"], "wrong archived winner")

    def tv(left, right):
        pairs = zip(results[left][2], results[right][2], strict=True)
        return math.fsum(abs(a - b) for a, b in pairs) / 2

    m, c = root["M"], root["C"]
    if m["visits"] == c["visits"] and m["q"] == c["q"]:
        group = "same"
    elif actions["MMC"] == c["played"]:
        group = "match"
    else:
        group = "miss"
    return {
        "state": root["state"],
        "group": group,
        **actions,
        "min_gap": min(t[1] for t in results.values()),
        "tv": tv("MMM", "CCC"),
        "tv_after_scale": tv("MMC", "CCC"),
        "blocked_m_to_c": blocked(root, "M", "C"),
        "blocked_c_to_m": blocked(root, "C", "M"),
    }


def contributions(before, after):
    """Propagate one local advantage per changed state through the C policy."""

    def rows(policy):
        return [
            transition(True, i, int(a)) if a != "x" else (0.0, i, i, i)
            for i, a in enumerate(policy)
        ]

    m, c = rows(before), rows(after)
    base = [0.0] * len(m)
    terms = {
        s: base for s, (a, b) in enumerate(zip(before, after, strict=True)) if a != b
    }
    # Each slip has discounted probability 0.9 / 3. At h steps remaining,
    # compare both actions with the same h-1 step M continuation. Propagate
    # earlier contributions on C so that a state receives all its revisits.
    for _ in range(512):
        prev = base
        base = [r + 0.3 * (prev[x] + prev[y] + prev[z]) for r, x, y, z in m]
        for s, old in terms.items():
            flow = [0.3 * (old[x] + old[y] + old[z]) for _, x, y, z in c]
            r, x, y, z = c[s]
            flow[s] += r + 0.3 * (prev[x] + prev[y] + prev[z]) - base[s]
            terms[s] = flow
    return {s: values[36] for s, values in terms.items()}


def changed_roots(folder, first, meta):
    saved = records(folder / f"rows-cliff-{first}.csv")
    for seed, raw in zip(range(first, first + N), saved, strict=True):
        row = decode("Cliff", seed, meta | raw, meta, compact=True)
        if row["pM"] == row["pC"]:
            continue
        require(row["horizon"] == 2, "unexpected horizon at changed fit")
        parts = contributions(row["pM"], row["pC"])
        require(
            abs(math.fsum(parts.values()) - (row["C"] - row["M"])) <= TOL,
            "unexplained reset return",
        )
        detail = []
        verify_choices("Cliff", row, detail)
        require(row["changed"]["noise"] == len(detail), "unchanged scale")
        for root in detail:
            yield {
                "first": first,
                "seed": seed,
                **cross(root),
                "contribution": parts[root["state"]],
            }


def summary(roots, fits):
    result = {
        "fits": fits,
        "changed_fits": len({r["seed"] for r in roots}),
        "changed_roots": len(roots),
        "matches_c": {s: sum(r[s] == r["CCC"] for r in roots) for s in SOURCES},
        "min_gap": min(r["min_gap"] for r in roots),
        "mean": math.fsum(r["contribution"] for r in roots) / fits,
    }
    for field in ("tv", "tv_after_scale"):
        result[field] = sum(r[field] > TOL for r in roots)
    for field in ("blocked_m_to_c", "blocked_c_to_m"):
        result[field] = [[r["seed"], r["state"], r[field]] for r in roots if r[field]]
    for group in ("same", "match", "miss"):
        parts = [r["contribution"] for r in roots if r["group"] == group]
        result[group] = {"roots": len(parts), "mean": math.fsum(parts) / fits}
    return result


def packet(width, capped, trace=None):
    """Exact arithmetic for the two-action test in _lambda/_tests/plan.rs."""
    require(width in (1, 4), "unsupported packet width")
    # Both actions get one initial prediction. A has a chance node. B ends.
    a = b = 1
    n = [0, 0, 0]
    weights = (95, 32, 1)
    rewards = (0, Fraction(-1, 32), 1)
    q, fixed = Fraction(0), Fraction(-1, 256)
    while a + b < 128:
        # Halving fills the lower count first and uses frozen Q to break ties.
        k = min(width, 128 - a - b)
        count = 0
        for i in range(k):
            left, right = a + count, b + i - count
            if left < right or (left == right and q > fixed):
                count += 1
        # Chance uses deficits at the offered total, before any units return.
        deficits = [
            (sum(n) + count) * p - 128 * v for p, v in zip(weights, n, strict=True)
        ]
        offer = [0, 0, 0]
        for _ in range(count):
            j = deficits.index(max(deficits))
            deficits[j] -= 128
            offer[j] += 1
        if trace is not None and count:
            trace[tuple(n)] = {"root": [a, b], "offered": offer}
        for j, units in enumerate(offer):
            # Each fresh request accepts one unit. The uncapped loop always
            # reaches another fresh request. Cached terminals accept all.
            fresh = n[j] == 0 or (j == 0 and not capped)
            n[j] += min(1, units) if fresh else units
        a, b = 1 + sum(n), b + k - count
        if sum(n):
            seen = [j for j in range(3) if n[j]]
            mass = sum(weights[j] for j in seen)
            mean = sum(weights[j] * rewards[j] for j in seen) / Fraction(mass)
            q = mean * Fraction(sum(n), a)
    require(a == b == 64, "unexpected packet quotas")
    return {"counts": n, "q0": str(q), "played": int(q < fixed)}


def packet_example():
    trace = {"M": {}, "C": {}}
    serial = {arm: packet(1, arm == "C") for arm in "MC"}
    wide = {arm: packet(4, arm == "C", trace[arm]) for arm in "MC"}
    # Compare allocations at the same chance counts, even though the
    # searches arrive there with different root visits and packet numbers.
    at = next(n for n, row in trace["M"].items() if row["offered"][2])
    return {
        "1": serial,
        "4": wide,
        "before_rare_outcome": {"counts": at, **{a: trace[a][at] for a in "MC"}},
    }


def report(folder, dump):
    panels = {
        int(r["first"]): r
        for r in records(folder / "panels.csv")
        if r["task"] == "Cliff"
    }
    result, fresh, rows = {}, [], []
    for first in OLD | FRESH:
        meta = panels[first]
        roots = list(changed_roots(folder, first, meta))
        info = summary(roots, N)
        require(info["changed_fits"] == int(meta["flips"]), "wrong fit count")
        require(info["changed_roots"] == int(meta["changed_noise"]), "scale count")
        require(
            info["same"]["roots"] == int(meta["changed_scale_only"]),
            "wrong count of unchanged Q and visits",
        )
        delta = float(meta["C"]) - float(meta["M"])
        require(abs(info["mean"] - delta) <= TOL, "unexplained panel return")
        result[first] = info
        rows.extend(roots)
        if first in FRESH:
            fresh.extend(roots)
    if dump:
        writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    result["fresh"] = summary(fresh, len(FRESH) * N)
    result["packet"] = packet_example()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="decision cap archive")
    parser.add_argument("--roots", action="store_true", help="changed roots as CSV")
    args = parser.parse_args()
    report(args.folder, args.roots)
