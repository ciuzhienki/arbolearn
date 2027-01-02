"""A retrospective readout comparison on recorded host policies. No search is run."""

import argparse
import csv
import gzip
import hashlib
import math
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
FRONTS = HERE.parent / "fronts"
WAVES = HERE.parent / "waves"
UNIT = 1 << 53
BOUND = Fraction(UNIT + 1, UNIT - 1) ** 2


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class Root(NamedTuple):
    panel: str
    seed: int
    budget: int
    method: str
    state: int
    key: int
    q: tuple
    weights: tuple
    counts: tuple
    policy: tuple
    action: int
    control: int


def winners(weights, policy):
    """Return the exact recorded ratio mode and an outer set for the internal Q winner."""
    require(all(1 <= w <= 32 for w in weights), "prior weights")
    require(
        all(0 <= p <= 1 for p in policy) and abs(math.fsum(policy) - 1) < 1e-12,
        "policy",
    )
    ratios = [Fraction(p) / w for p, w in zip(policy, weights, strict=True)]
    peak = max(ratios)
    possible = tuple(a for a, x in enumerate(ratios) if x * BOUND >= peak)
    return ratios.index(peak), possible, ratios.count(peak)


def integers(value):
    return tuple(map(int, value.split(",")))


def fronts(folder):
    controls = {}
    with (FRONTS / "selection.tsv").open() as file:
        for r in csv.DictReader(file, delimiter="\t"):
            if r["family"] == "C":
                controls[4 if r["task"] == "Tag" else 32, int(r["budget"])] = r[
                    "chosen"
                ]
    evidence = {
        name: h
        for h, name in (
            r.split() for r in (FRONTS / "observations.sha256").read_text().splitlines()
        )
    }
    for stage, maps in (("development", 24), ("validation", 48)):
        raw = gzip.decompress((folder / f"{stage}.txt.gz").read_bytes())
        require(hashlib.sha256(raw).hexdigest() == evidence[stage], "fronts payload")
        lines = iter(raw.decode("ascii").splitlines())
        for width in [4, 32]:
            for _ in range(maps):
                w, seed, s, key, *rest = map(int, next(lines).split())
                require(w == width and len(rest) == 64, "map")
                q, p, _ = next(lines).split()
                for _ in range(31):
                    next(lines)
                for budget in [32, 128]:
                    # Each tree configuration emits all 32 starts in order.
                    # Only start zero in each group includes a K probability row.
                    first = {}
                    for _ in range(10 if width == 4 else 14):
                        row = next(lines).split()
                        require(tuple(map(int, row[1:4])) == (budget, s, key), "start")
                        first[row[0]] = row
                        for _ in range(31):
                            require(len(next(lines).split()) == 9, "unexpected policy")
                    for depth in [4, 8]:
                        require(next(lines).startswith(f"F{depth} "), "flat")
                    control = int(first[controls[width, budget]][4])
                    for method in ["K0.25", "K1"]:
                        fields = first[method]
                        require(len(fields) == 10, "missing K record")
                        yield Root(
                            stage,
                            seed,
                            budget,
                            method,
                            s,
                            key,
                            integers(q),
                            integers(p),
                            integers(fields[8]),
                            tuple(map(float, fields[9].split(","))),
                            int(fields[4]),
                            control,
                        )


def waves(folder):
    sys.path.insert(0, str(WAVES))
    from oracle import Game, starts
    from records import decode
    from workload import load, workloads

    cells = workloads(load(WAVES / "reveals.json"))
    source = (folder / "paired.txt.gz").read_bytes()
    receipts = {
        name: h
        for h, name in (
            s.split() for s in (WAVES / "records.sha256").read_text().splitlines()
        )
    }
    require(
        hashlib.sha256(source).hexdigest() == receipts["paired.txt.gz"], "waves payload"
    )
    paired = gzip.decompress(source)
    parsed = decode(paired, cells)
    for panel in ("a", "b"):
        for width in (4, 32):
            seed = cells[f"{panel}-{width}-32-1024"][3]
            game = Game(width, seed)
            addresses = list(starts(seed, len(game.pairs)))[:1024]
            for budget in (32, 128):
                prefix = f"{panel}-{width}-{budget}-"
                rows = parsed[prefix + "1024"].roots
                for size in (1, 64):
                    require(
                        parsed[prefix + str(size)].roots == rows[:size],
                        "repeated prefix",
                    )
                for r, address in zip(rows, addresses, strict=True):
                    s, key, q, actions, counts, policy, _ = r
                    require((s, key) == address and q == game.q[s], "map reference")
                    _, weights, _ = game.row((0, *game.pairs[s]))
                    yield Root(
                        panel,
                        seed,
                        budget,
                        "K0.25",
                        s,
                        key,
                        q,
                        weights,
                        counts,
                        policy,
                        actions[3],
                        actions[6],
                    )


def summarize(roots):
    from importlib.util import module_from_spec, spec_from_file_location

    source = HERE.parent / "segments/oracle.py"
    spec = spec_from_file_location("offset", source)
    offsets = module_from_spec(spec)
    spec.loader.exec_module(offsets)
    grouped = defaultdict(list)
    available = set()
    for r in roots:
        identity = r.seed, r.state, r.method, r.budget
        require(identity not in available, "repeated observation")
        available.add(identity)
        width = len(r.q)
        require(width == len(r.weights) == len(r.policy) == len(r.counts), "width")
        require(
            0 <= r.control < width and r.action == r.policy.index(max(r.policy)),
            "played action",
        )
        require(
            list(r.counts)
            == offsets.allocate(r.weights, r.budget, offsets.odd(r.key, 0)),
            "root visits",
        )
        require(
            all((n > 0) == (p > 0) for n, p in zip(r.counts, r.policy, strict=True)),
            "support",
        )
        chosen, possible, ties = winners(r.weights, r.policy)
        best = max(r.q)
        low = min(r.q[a] for a in possible)
        high = max(r.q[a] for a in possible)
        played = r.q[r.action]
        value = r.q[chosen]
        change = value - played
        span = best - min(r.q)
        covered = max(q for n, q in zip(r.counts, r.q, strict=True) if n)
        fields = (
            1,
            int(chosen != r.action),
            int(change > 0),
            int(change < 0),
            int(change <= -4),
            int(0 < span <= -4 * change),
            int(0 < span <= 4 * change),
            int(ties > 1),
            int(len(possible) > 1),
            int(low != high),
            best - r.q[r.control],
            best - played,
            best - value,
            best - high,
            best - low,
            best - covered,
            int(played == best),
            int(value == best),
        )
        task = "Tag" if width == 4 else "Stations"
        for support in ("all", "full") if all(r.counts) else ("all", "partial"):
            grouped[r.panel, task, r.budget, r.method, support].append(
                (fields, change, r.seed, r.state, r.key)
            )
    header = (
        "panel task budget method support n changed up down down4 severe_loss severe_win "
        "ties uncertain score_uncertain control_regret mode_regret ratio_regret "
        "Q_min_regret Q_max_regret missed mode_hits ratio_hits worst seed state key"
    )
    yield header.split()
    for group, rows in grouped.items():
        totals = map(sum, zip(*(row[0] for row in rows), strict=True))
        worst = min(rows, key=lambda x: x[1])
        yield (*group, *totals, *worst[1:])


def table(records):
    return "".join("\t".join(map(str, row)) + "\n" for row in summarize(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fronts", type=Path)
    parser.add_argument("--waves", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    require(args.fronts or args.waves, "provide at least one archive")
    for label, folder, reader in [
        ("fronts", args.fronts, fronts),
        ("waves", args.waves, waves),
    ]:
        if folder:
            output = table(reader(folder))
            if args.show:
                print(output, end="")
            else:
                require(output.encode() == (HERE / f"{label}.tsv").read_bytes(), label)
                print("verified", label)
