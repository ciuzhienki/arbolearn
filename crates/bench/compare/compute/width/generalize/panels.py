"""Recreate all empirical inputs and check decisions for paired discount changes."""

import csv
import gzip
import math
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "clock")]

from clock import decision
from clock import review as previous
from oracle import Stream
from plan import DRAWS, require

prior = previous.prior
NAMES = ("zero", "native")
MIX = ("1", "2", "3", "4")
LEARNED = ("protected", "exact")


class Arm(NamedTuple):
    moves: tuple
    costs: tuple
    regret: tuple
    ns: int
    assign: int
    rank: int


def choice(menu, root, n, g, mix):
    depth = n // 2
    carry = (1 - g**depth) / ((1 - g) * depth)
    backed = [carry * q + (1 - carry) * 9 * p for _, _, q, p, _, _ in menu]
    if mix:
        w = int(mix) / 4
        a, b = [
            (1 - w) * (root.q[i] + root.r[i]) / 2 + w * y
            for (i, *_), y in zip(menu, backed, strict=True)
        ]
        return menu[int(b > a + 1e-8)][0]
    sum2 = math.fsum(
        first + (depth - 1) * ((1 - g) * (9 * p - q) / g) ** 2
        for _, _, q, p, first, _ in menu
    )
    factor = math.sqrt(depth) / max(1e-8, math.sqrt(sum2 / (2 * n)))
    scores = [x[1] + factor * y for x, y in zip(menu, backed, strict=True)]
    return menu[int(scores[1] > scores[0])][0]


def inputs(lines, seed, weights):
    rng = Stream(seed)
    for data in prior.roots("contracts", seed):
        *row, estimate, raw = next(lines)
        scores, root, pick = prior.verify_root(row, data, weights)
        hits = tuple(map(int, raw.split(",")))
        menu = decision.branches(root, float(estimate), hits)
        require(
            choice(menu, root, 32, 0.90, "0") == root.mean[0], "zero-weight control"
        )
        rates = [rng.uniform() for _ in hits]
        sampler = Stream(rng.next())
        require(rng.next() == data[1], "seed mismatch")
        for forecast in (None, root.q, root.r):
            for j, p in enumerate(rates):
                n = sum(sampler.uniform() < p for _ in range(16))
                if forecast is None:
                    require(n == hits[j], "payment mismatch")
                else:
                    require(abs(9 * n / 16 - forecast[j]) < 1e-10, "critic mismatch")
        yield scores, root, pick, menu


def arm(row, name, costs, menus, g, signature):
    tag, label, t, s, r, *cells = row
    ns, assign, rank = map(int, (t, s, r))
    require(
        (tag, label) == ("D", name) and 0 <= assign + rank <= ns and ns > 0, "batch"
    )
    require(
        (assign == 0 or name in LEARNED)
        and (rank == 0 or name in MIX)
        and min(assign, rank) >= 0,
        "overhead",
    )
    actions, losses = [], []
    for cell, n, (_, root, pick, menu) in zip(cells, costs, menus, strict=True):
        action, used, initial, recurrent, *first = map(int, cell.split(","))
        expected_first = [root.mean[0]] if name == "zero" or name in MIX else []
        require(first == expected_first, "stored prior or zero-weight tie")
        require(used == n == recurrent and initial == 1, "model work")
        expected = (
            choice(menu, root, n, g, name if name in MIX else None) if n else pick
        )
        require(action == expected, "discounted action")
        actions.append(action)
        losses.append(root.best - root.truth[action])
    require(sum(costs) == (0 if name == "zero" else 256), "pool budget")
    signature.update(("\t".join([name, *cells]) + "\n").encode())
    return Arm(tuple(actions), costs, tuple(losses), ns, assign, rank)


def read(path, jobs, signature):
    require(path.is_file(), f"missing panel at {path}")
    weights = prior.parse((prior.PRIOR / "coefficients.tsv").read_text())[
        "contracts", 32
    ]
    with gzip.open(path, "rt", encoding="ascii") as stream:
        lines = csv.reader(stream, delimiter="\t")
        for panel, index, seed, mix in jobs:
            mark, p, i, key, fit, draws = next(lines)
            require(
                (mark, p, int(i), int(key)) == ("P", panel, index, seed), "pool order"
            )
            require(int(fit) > 0 and int(draws) == DRAWS["contracts"], "fit cost")
            menus = list(inputs(lines, seed, weights))
            estimates = [x[0] for x in menus]
            plans = {"zero": (0,) * 8}
            targets = panel.startswith("blind-")
            if targets:
                plans["protected"] = tuple(16 * x for x in prior.protect(estimates))
                plans["exact"] = tuple(16 * x for x in prior.maximize(estimates)[16][1])
            order = (*NAMES, mix, *LEARNED) if targets else (*NAMES, *MIX)
            offset = index % len(order)
            scales = ((65, 99) if index % 2 == 0 else (99, 65)) if targets else (90,)
            for factor in scales:
                code, g, setup = next(lines)
                require(
                    code == "G" and int(g) == factor and int(setup) > 0,
                    "discount order",
                )
                signature.update(f"{p}\t{i}\t{key}\t{g}\n".encode())
                groups = {}
                for name in (*order[offset:], *order[:offset]):
                    groups[name] = arm(
                        next(lines),
                        name,
                        plans.get(name, (32,) * 8),
                        menus,
                        factor / 100,
                        signature,
                    )
                first = tuple(
                    root.best - root.truth[root.mean[0]] for _, root, _, _ in menus
                )
                yield panel, index, factor, int(fit), int(setup), groups, first
        require(next(lines, None) is None, "extra records")
