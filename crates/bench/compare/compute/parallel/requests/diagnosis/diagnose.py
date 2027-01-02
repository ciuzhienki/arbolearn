"""Explain the registered Tag disagreement without running either planner.

Run `python3 -BS diagnosis/diagnose.py --records DIR` from the requests folder. The record contains actions only. All probabilities below come from replay.

The independent integer game computes optimal returns by backward induction. In Tag each turn swaps the mover. Subtract the child's optimal return from the reward and maximize over all moves. A terminal state contributes zero.

For K, use ticks in the mover's coordinates. An occupied edge has score `q = reward - child value`. The policy is proportional to `w / (z - q)`, with z above all scores. At size m the penalty in ticks is `lambda = 8 / sqrt(m - 1)`. The equation `sum(w / (z - q)) = sum(w) / lambda` has a unique solution by strict decrease from infinity to zero.

Changing sibling order leaves this solution and the policy expectation unchanged in real arithmetic. A node averages its forecast and m - 1 copies of that expectation. Matching the integer trees up to sibling order proves exact equality by induction. Rational bounds on the averages certify the maximizing pair.

Decimal bisection illustrates the real solution. Separate models use the worker's normalized payoffs and Newton order to test sensitivity to rounding. They cannot identify which instructions executed on the device.
"""

import argparse
import gzip
import sys
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from math import sqrt, ulp
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panels as p
import results
import review
from panels import reference as ref
from panels import require


def locate(folder):
    source = p.sources()
    p.checked(p.HERE / "source.sha256", source)
    p.checked(p.HERE / "records.sha256", p.listing(folder, folder.iterdir()))
    keys = p.load(p.HERE / "reveals.json")
    review.verify_session(p.load(folder / "runtime.json"), keys, source)
    cases = p.cells(keys)
    runs = results.decode(
        gzip.decompress((folder / "paired.txt.gz").read_bytes()), cases
    )
    flips = {}
    for name, run in zip(cases, runs, strict=True):
        for group, calls in enumerate(run.actions):
            for budget in p.BUDGETS:
                for scope in p.SCOPES:
                    cpu = calls[scope, f"c{budget}"]
                    gpu = calls[scope, f"g{budget}"]
                    if cpu != gpu:
                        for lane, (c, g) in enumerate(zip(cpu, gpu, strict=True)):
                            if c != g:
                                tag = name, group, budget, lane, c, g
                                flips.setdefault(tag, []).append(scope)
    require(len(flips) == 1, "expected one distinct root disagreement")
    (((name, group, budget, lane, cpu, gpu), scopes),) = flips.items()
    w, n, seed, _ = cases[name]
    require(tuple(scopes) == p.SCOPES and w == 4, "expected both Tag services")
    state, key = p.starts(w, n, seed, group)[lane]
    game = ref.Game(w, seed)
    pos = (0, *game.pairs[state])
    q = game.q[state]
    require(q[cpu] == q[gpu] == max(q), "different exact returns")
    print(f"{name} seed={seed:#x} group={group} budget={budget} lane={lane}")
    print(f"state={state} pos={pos} key={key:#x} CPU={cpu} GPU={gpu} scopes={scopes}")
    print(f"Optimal continuation in ticks of 1/32 gives {q}. Both regrets are zero.")
    return build(game, pos, key, budget + 1, 0), cpu, gpu


@dataclass(frozen=True)
class Node:
    slot: int
    size: int
    forecast: int
    edges: tuple

    def signature(self):
        items = tuple((w, r, child.signature()) for w, r, child in self.edges)
        return self.size, self.forecast, tuple(sorted(items))

    def bounds(self):
        if not self.edges:
            return Fraction(self.forecast), Fraction(self.forecast)
        rows = [score_bounds(edge) for edge in self.edges]
        return tuple(
            (self.forecast + (self.size - 1) * extreme) / self.size
            for extreme in (min(lo for lo, _ in rows), max(hi for _, hi in rows))
        )


def score_bounds(edge):
    _, reward, child = edge
    lo, hi = child.bounds()
    return reward - hi, reward - lo


def build(game, pos, key, size, slot):
    moves, weights, forecast = game.row(pos)
    counts = ref.allot(weights, size - 1, key, slot)
    if slot == 0:
        require(all(counts), "root action absent")
        print(f"Root prior weights {weights} and allocated credits {counts}")
    edges = []
    start = slot + 1
    for count, weight, (reward, child) in zip(counts, weights, moves, strict=True):
        if count:
            edges.append((weight, reward, build(game, child, key, count, start)))
            start += count
    require(start == slot + size, "credit interval")
    return Node(slot, size, forecast, tuple(edges))


def permutations(left, right):
    """Recover a matching of integer branches and the local ordering changes."""

    def labels(node):
        return [(w, r, child.signature()) for w, r, child in node.edges]

    a, b = labels(left), labels(right)
    order = [None] * len(a)
    for i, j in zip(
        sorted(range(len(a)), key=a.__getitem__),
        sorted(range(len(b)), key=b.__getitem__),
        strict=True,
    ):
        require(a[i] == b[j], "unequal branch signatures")
        order[i] = j
        yield from permutations(left.edges[i][2], right.edges[j][2])
    if a != b:
        yield left, right, order


def certify(root, lo, hi):
    w, r, left = root.edges[lo]
    weight, reward, right = root.edges[hi]
    require(
        (w, r, left.signature()) == (weight, reward, right.signature()),
        "unequal root branches",
    )
    lower, _ = score_bounds(root.edges[lo])
    for i, edge in enumerate(root.edges):
        if i not in (lo, hi):
            upper = score_bounds(edge)[1]
            require(edge[0] <= w and upper < lower, "unproved maximum")
            print(f"Action {i} has K score at most {upper} ticks.")
    print(
        f"Exact K tie at actions {lo} and {hi}. Both scores are at least {lower} ticks."
    )
    ((first, second, order),) = permutations(left, right)
    for node in (first, second):
        items = []
        for edge in node.edges:
            a, b = score_bounds(edge)
            require(a == b, "uncertain local score")
            items.append((edge[0], str(a)))
        print(f"Slot {node.slot} scans (weight, score in ticks) {items}")
    return first.slot, second.slot, order


def bisect(node):
    if not node.edges:
        return Decimal(node.forecast), []
    rows = [(w, r - bisect(child)[0]) for w, r, child in node.edges]
    scale = Decimal(8) / Decimal(node.size - 1).sqrt()
    target = sum(w for w, _ in rows) / scale
    left = max(q for _, q in rows)
    right = left + scale
    for _ in range(300):
        z = (left + right) / 2
        if z in (left, right):
            break
        if sum(w / (z - q) for w, q in rows) > target:
            left = z
        else:
            right = z
    raw = [w / (right - q) for w, q in rows]
    mass = sum(raw)
    policy = [v / mass for v in raw]
    mean = sum(prob * q for prob, (_, q) in zip(policy, rows, strict=True))
    return (node.forecast + (node.size - 1) * mean) / node.size, policy


def binary64(root, fused=False, align=None):
    """Model the scalar reductions. One final conversion gives a fused dot update."""
    trace = {}

    def value(node):
        if not node.edges:
            return node.forecast / 32, []
        rows = [(w, r / 32 - value(child)[0]) for w, r, child in node.edges]
        if align and node.slot == align[0]:
            rows = [rows[i] for i in align[1]]
        total = sum(w for w, _ in rows)
        best = max(q for _, q in rows)
        d = sum(w for w, q in rows if q == best) / total
        penalty = 0.25 / sqrt(node.size - 1)
        probes = trace[node.slot] = []
        for _ in range(49):
            mass = slope = weighted = 0.0
            raw = []
            for w, q in rows:
                divisor = d + (best - q) / penalty
                term = w / divisor
                raw.append(term)
                mass += term
                slope += term / divisor
                if fused:
                    weighted = float(Fraction(term) * Fraction(q) + Fraction(weighted))
                else:
                    weighted += term * q
            probes.append((d, mass, slope))
            if d >= 1 or mass <= (1 + 2e-14) * total:
                break
            d = min(1.0, d + (mass - total) / slope)
        mean = weighted / mass
        if len(rows) <= 2:
            # On this tree the short branches in the device code give the same mean.
            require(all(q == mean for _, q in rows), "short branch differs")
        forecast = node.forecast / 32
        return (forecast + (node.size - 1) * mean) / node.size, [v / mass for v in raw]

    _, policy = value(root)
    return policy, trace


def diagnose(folder):
    root, cpu, gpu = locate(folder)
    lo, hi = sorted((cpu, gpu))
    first, second, order = certify(root, lo, hi)
    print(
        f"Probability gaps below use action {hi} minus action {lo}. Only actions were recorded."
    )
    with localcontext() as ctx:
        ctx.prec = 72
        _, policy = bisect(root)
        require(abs(policy[hi] - policy[lo]) < Decimal("1e-65"), "bisection check")
        print(
            f"Bisection gives each maximizer about {policy[lo]:.36f}. The exact gap is zero."
        )
    for fused, observed in ((False, cpu), (True, gpu)):
        policy, trace = binary64(root, fused)
        gap = policy[hi] - policy[lo]
        choice = results.first(policy)
        require(choice == observed, "model does not reproduce recorded action")
        print(
            f"Fused weighted sums={fused} probabilities={policy[lo]}, {policy[hi]} "
            f"gap={gap} ({gap / ulp(policy[lo]):g} ulp) choice={choice}"
        )
        if not fused:
            probes = zip(trace[first], trace[second], strict=True)
            step, x, y = next((i, a, b) for i, (a, b) in enumerate(probes) if a != b)
            require(x[0] == y[0] and x[1] != y[1], "expected mass discrepancy")
            print(
                f"First unequal Newton probe (zero-based) {step} gives masses "
                f"{x[1].hex()} and {y[1].hex()} at the same offset."
            )
        aligned, _ = binary64(root, fused, (second, order))
        require(aligned[lo] == aligned[hi], "alignment failed to restore the tie")
    print(
        "Matching the scan order restores both ties. The recorded comparisons remain invalid."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    diagnose(cli.parse_args().records)
