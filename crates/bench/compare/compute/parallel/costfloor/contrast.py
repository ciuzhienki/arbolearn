"""Directed bounds on teacher error for the already opened Go development panel."""

import argparse
import sys
from fractions import Fraction as F
from math import fsum
from pathlib import Path

import cert
import invert

HERE = Path(__file__).resolve().parent
BOARDS = HERE.parent / "boards"
sys.path.insert(0, str(BOARDS))
# isort: split
import oracle
import replay
from plans import GAMES, legal
from positions import BETAS, COUNTS, expect, weights

SCALE = 10**24
DIGITS = 11


def ceiling(x):
    return F(-(-x.numerator * SCALE // x.denominator), SCALE)


def lower(x):
    return F((x.numerator * SCALE) // x.denominator, SCALE)


def format_bound(val, up=False):
    scale = 10**DIGITS
    n = val * scale
    integer = -(-n.numerator // n.denominator) if up else n.numerator // n.denominator
    return f"{integer // scale}.{integer % scale:0{DIGITS}d}"


def prefix(p, s, m):
    """Exact sum of squared differences with prior mass preserved outside the prefix."""
    order = sorted(range(len(p)), key=lambda i: (-p[i], i))
    ph = sum(p[i] for i in order[:m])
    sh = sum(s[i] for i in order[:m])
    total = sum(p)
    mass = sum(s)
    tail = sum((s[i] * total - p[i] * mass) ** 2 for i in order[m:])
    head = sum(s[i] ** 2 for i in order[:m])
    if not m:
        return F(tail, (total * mass) ** 2)
    return F(
        tail * sh**2 + head * (ph * mass - sh * total) ** 2, (total * mass * sh) ** 2
    )


def entry(p, q, beta, k):
    lo, _, s = weights(p, q, beta)
    ref = oracle.check(p, q, beta, k)
    expect(
        s == ref["scores"]
        and all(a == ref["lo"] * b for a, b in zip(lo, p, strict=True)),
        "weights",
    )
    budget = ref["queries"]
    m = budget.numerator // budget.denominator
    target = prefix(p, s, m)
    if m < len(p):
        target += (budget - m) * (prefix(p, s, m + 1) - target)
    expect(abs(float(target) - ref["interpolated_head_mse"]) < 1e-15, "interpolation")
    price = ceiling(budget)
    floor = lower(cert.lower_bound(s, lo, price))
    expect(floor <= ref["teacher_mse"] + 1e-14, "exceeds a valid estimator")
    return {
        "scores": s,
        "lo": lo,
        "budget": price,
        "floor": floor,
        "prefix": ceiling(target),
        "prior": ref["prior_mse"],
        "sample": ref["sample_mse"],
        "ticket": ref["teacher_mse"],
        "signed": ref["corrected_mse"],
        "support": ref["support_floor"],
    }


def mean(items, name):
    return sum(t[name] for t in items) / len(items)


def aggregate(rows):
    budget = mean(rows, "budget")
    target = mean(rows, "prefix")
    floor = mean(rows, "floor")
    groups = [(r["scores"], r["lo"]) for r in rows]
    pooled = cert.pooled_lower_bound(groups, budget)
    return {
        "roots": len(rows),
        "budget_up": format_bound(budget, True),
        "prefix_up": format_bound(target, True),
        "floor_down": format_bound(floor),
        "pooled_down": format_bound(pooled),
        "necessary_down": format_bound(invert.required(groups, target)),
        "root_gaps": sum(r["floor"] > r["prefix"] for r in rows),
        "blocked": int(floor > target),
        "pooled_blocked": int(pooled > target),
        **{
            field: format(fsum(r[field] for r in rows) / len(rows), ".9g")
            for field in ("prior", "sample", "ticket", "signed", "support")
        },
    }


def menus(records):
    key = bytes.fromhex((BOARDS / "reveal.txt").read_text())
    _, dense, _, _, _ = replay.read(records, key)
    for beta in BETAS:
        for k in COUNTS:
            panel = []
            for phase, title in enumerate(("early", "middle", "late")):
                current = []
                for game in range(GAMES):
                    policy, data = dense[game, phase]
                    ids = legal(policy)
                    p = tuple(policy[i] for i in ids)
                    q = tuple(data[i] for i in ids)
                    current.append(entry(p, q, beta, k))
                panel.extend(current)
                yield {"beta": beta, "k": k, "phase": title, **aggregate(current)}
            yield {"beta": beta, "k": k, "phase": "all", **aggregate(panel)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    for i, row in enumerate(menus(parser.parse_args().records)):
        if i == 0:
            print(*row, sep="\t")
        print(*row.values(), sep="\t", flush=True)
