"""Replay the observation streams for a post hoc audit of --leaf-cross.

The risk labels use true outcome support only after search. This script
checks the primary archive first and never selects an action or a fit.
"""

import argparse
import math
import sys
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "bench/compare/budget"))

from leaf_cross import (
    BUDGETS,
    DATA,
    EPS,
    FITS,
    PANELS,
    TASKS,
    archive,
    check_index,
    read,
    require,
)
from menus.means.oracle import MASK, words


def inputs(seed, task):
    # Task::scenario draws the eight rates even on grids. Rng::index
    # consumes at least one more word, including on the forced task.
    def uniform(rng):
        return min(((next(rng) >> 11) + 0.5) * 2**-53, math.nextafter(1.0, 0.0))

    rng = words(seed)
    rates = [uniform(rng) for _ in range(8)]
    states, _, draws, _ = TASKS[task]
    roots = len(states)
    while (next(rng) * roots) & MASK < (1 << 64) % roots:
        pass
    streams = {}
    for m in "AB":
        stream = words(next(rng))
        streams[m] = [uniform(stream) for _ in range(draws)]
    return rates, streams


def contract_samples(seed):
    rates, streams = inputs(seed, "Contracts")
    counts = {
        m: [
            sum(u < p for u in draws[16 * i : 16 * i + 16]) for i, p in enumerate(rates)
        ]
        for m, draws in streams.items()
    }
    return rates, counts


def contracts(seed, runs):
    rates, counts = contract_samples(seed)
    ranks = {m: [(x, -i) for i, x in enumerate(row)] for m, row in counts.items()}
    maximum = 0.0
    for (model, _, _), run in runs.items():
        picks = {name: int(moves[0]) for name, moves in run.moves.items()}
        for name, i in picks.items():
            # Open at zero, then receive p for 511 steps.
            error = abs(9 * (1 - 0.9**511) * rates[i] - run.scores[name])
            require(error <= 1e-12, "incorrect true contract return")
            maximum = max(maximum, error)
        # A common visited set must contain all diagnostic picks and
        # cannot include an action outranking either one-step winner.
        allowed = set(range(8))
        other = "B" if model == "A" else "A"
        for name, source in (("one_s", model), ("one_x", other)):
            top = ranks[source][picks[name]]
            allowed.intersection_update(
                i for i, r in enumerate(ranks[source]) if r <= top
            )
        need = {a for p, a in picks.items() if p != "play"}
        require(
            need <= allowed and len(need) <= run.visited <= len(allowed),
            "impossible contract support",
        )
    return maximum


@cache
def outcomes(state, action):
    # Every slip has positive true probability. A fall resets to 36.
    r, c = divmod(state, 12)
    edges = []
    for offset in (-1, 0, 1):
        dr, dc = ((-1, 0), (0, 1), (1, 0), (0, -1))[(action + offset) % 4]
        y, x = r + dr, c + dc
        t = 12 * y + x if 0 <= y < 4 and 0 <= x < 12 else state
        fall = 37 <= t < 47
        edges.append((36 if fall else t, fall))
    return tuple(edges)


FALL = {
    (s, a): i
    for s, a in product(range(37), range(4))
    for i, (_, hazard) in enumerate(outcomes(s, a))
    if hazard
}


def grid_slots(seed, task):
    _, streams = inputs(seed, task)
    result = {}
    for model, draws in streams.items():
        # The two side probabilities and 1/3 differ by a final bit.
        # Reject any seed near a boundary that could use an extra word.
        slots = []
        for u in draws:
            x = 3 * u
            require(min(abs(x - 1), abs(x - 2), 3 - x) > 1e-12, "ambiguous bucket")
            slots.append(int(x))
        result[model] = slots
    return result


def cliff_counts(seed):
    counts = {}
    for model, slots in grid_slots(seed, "Cliff").items():
        counts[model] = {}
        for edge, i in FALL.items():
            s, a = edge
            start = (4 * s + a) * 16
            counts[model][edge] = slots[start : start + 16].count(i)
    return counts


def exposed(moves):
    seen, stack, risk = set(), [36], set()
    while stack:
        s = stack.pop()
        if s in seen or s == 47:
            continue
        seen.add(s)
        action = int(moves[s])
        for t, fall in outcomes(s, action):
            stack.append(t)
            if fall:
                risk.add((s, action))
    return risk


def audit(fits, index):
    check_index(fits, index)
    worst = 0.0
    groups = defaultdict(list)
    misses = []
    for panel in PANELS:
        for seed in range(1000 * panel, 1000 * panel + FITS):
            worst = max(worst, contracts(seed, fits[panel, "Contracts", seed]))
            runs = fits[panel, "Cliff", seed]
            counts = cliff_counts(seed)
            for model, other in (("A", "B"), ("B", "A")):
                missed = {edge for edge, count in counts[model].items() if count == 0}
                reached = {}
                for policy, alloc in product(("play", "q"), "sx"):
                    readout = "play" if policy == "play" else alloc
                    touched, scores = [], []
                    for b in BUDGETS:
                        run = runs[model, alloc, b]
                        risk = exposed(run.moves[readout])
                        score = run.scores[readout]
                        require(risk or score >= -10 - EPS, "unexplained cliff penalty")
                        reached[f"{policy}_{alloc}_{b}"] = risk
                        touched.append(int(bool(missed & risk)))
                        scores.append(score)
                    key = panel, model, policy, alloc, *touched
                    groups[key].append((seed, max(0.0, scores[0] - scores[1])))
                for edge in sorted(missed):
                    s, a = edge
                    misses.append(
                        {
                            "panel": panel,
                            "seed": seed,
                            "model": model,
                            "state": s,
                            "action": a,
                            "other_falls": counts[other][edge],
                            **{k: int(edge in r) for k, r in reached.items()},
                        }
                    )
    table = []
    names = ("panel", "model", "policy", "alloc", "short", "long")
    for key in product(PANELS, "AB", ("play", "q"), "sx", (0, 1), (0, 1)):
        data = groups[key]
        top, seed = max(((v, -s) for s, v in data), default=(0.0, 0))
        table.append(
            dict(zip(names, key, strict=True))
            | {
                "fits": len(data),
                "events": sum(v > EPS for _, v in data),
                "total_loss": math.fsum(v for _, v in data),
                "worst": top,
                "worst_seed": -seed if data else "",
            }
        )
    return worst, misses, table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    with (
        args.cases.open(encoding="utf-8", newline="") as stream,
        (DATA / "losses.csv").open(encoding="utf-8", newline="") as index,
    ):
        worst, misses, table = audit(read(stream), index)
    print("maximum contract return error", worst)
    archive("omissions", misses, args.write)
    archive("exposure", table, args.write)


if __name__ == "__main__":
    main()
