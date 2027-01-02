"""Compare readouts of the recorded transport queue on one fixed audit per board."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "transport"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE.parent / "resident"))
import boards
import check
import order
import solution
import transition
from study import require

BUDGETS = (32, 128)
UNKNOWN = (-1, 1)


def evidence(root, events):
    """Pool identical oriented boards within this trace. Leave unseen edges open."""
    recorded = defaultdict(dict)
    reached = {root}
    for parent, action, terminal in events.values():
        require(parent in reached, "unreachable parent")
        child = transition.successor(parent, action)
        require(terminal == transition.terminal(child), "wrong terminal flag")
        recorded[parent][action] = child
        reached.add(child)

    @cache
    def interval(state):
        if transition.terminal(state):
            margin = state[0].bit_count() - state[1].bit_count()
            v = (margin > 0) - (margin < 0)
            return v, v
        children = [edge(state, a) for a in boards.legal(state)]
        return tuple(map(max, zip(*children, strict=True)))

    def edge(parent, action):
        child = recorded.get(parent, {}).get(action)
        if child is None:
            return UNKNOWN
        lo, hi = interval(child)
        return -hi, -lo

    return {a: edge(root, a) for a in boards.legal(root)}


def scores(root, out, legal):
    """Q is indexed by action and absolute player. The board is mover-relative."""
    p = root[2]
    require(p in (0, 1), "invalid player")
    for field in ("value", "policy_value", "qvalues"):
        values = out[field]
        require(
            all(x == -y for x, y in zip(values[::2], values[1::2], strict=True)),
            "non-opposite player scores",
        )
    q = {a: out["qvalues"][2 * a + p] for a in legal}
    pi = {a: out["improved"][a] for a in legal}
    estimate = math.fsum(q[a] * pi[a] for a in legal)
    require(abs(estimate - out["policy_value"][p]) <= 2**-24, "policy value mismatch")
    return q, pi


def maxima(options, score):
    best = max(score[a] for a in options)
    return {a for a in options if score[a] == best}


def diagnose(labels, visits, chosen, q, pi, bounds, terminal):
    """Only archived scores select moves. Exact labels score them and bound losses."""
    legal = set(labels)
    require(legal == q.keys() == pi.keys() == bounds.keys(), "legal support mismatch")
    require(
        all(lo <= labels[a] <= hi for a, (lo, hi) in bounds.items()),
        "label outside recorded bounds",
    )
    seen = {a for a in legal if visits[a]}
    require(len(seen) >= 2, "need two visited actions")
    second = sorted((visits[a] for a in seen), reverse=True)[1]
    pair = {a for a in seen if visits[a] >= second}
    leaders = maxima(seen, visits)
    require(chosen in leaders, "choice outside visit leaders")
    candidates = {
        "lead_q": maxima(leaders, q),
        "lead_mode": maxima(leaders, pi),
        "q": maxima(seen, q),
        "mode": maxima(legal, pi),
    }
    selected = {name: min(options) for name, options in candidates.items()}

    def best(actions):
        return max(labels[a] for a in actions)

    value = labels[chosen]
    loss = best(legal) - value
    lo, hi = bounds[chosen]
    others = [bounds[a] for a in legal if a != chosen]
    floor = max(0, max(l for l, _ in others) - hi)
    ceiling = max(0, max(h for _, h in others) - lo)
    require(floor <= loss <= ceiling, "regret outside evidence interval")
    fixed = {a for a, (lower, upper) in bounds.items() if lower == upper}
    flat = len(set(labels.values())) == 1
    row = Counter(
        roots=1,
        moves=len(legal),
        nonflat=not flat,
        missing=len(legal - seen),
        zero_mass=sum(pi[a] == 0 for a in legal),
        tied=len(leaders) > 1,
        pair_tie=len(pair) > 2,
        loss=loss,
        mistakes=loss > 0,
        severe=loss == 2,
        coverage=best(legal) - best(seen),
        outside=best(seen) - best(pair),
        runner=best(pair) - best(leaders),
        within=best(leaders) - value,
        terminal=terminal > 0,
        terminal_miss=terminal > 0 and loss > 0,
        certified=ceiling == 0,
        refuted=floor > 0,
        fixed=len(fixed),
        fixed_decisive=sum(labels[a] != 0 for a in fixed),
        fixed_wrong_sign=sum(labels[a] != 0 and q[a] * labels[a] <= 0 for a in fixed),
        tied_below_best=len(leaders) > 1 and best(leaders) < best(legal),
        q_outside=sum(q[a] < l or q[a] > h for a, (l, h) in bounds.items()),
        alternatives=selected["q"] != selected["mode"],
    )
    for name, move in selected.items():
        delta = labels[move] - value
        row[name + "_change"] = move != chosen
        row[name + "_within_flat"] = move != chosen and flat
        row[name + "_same_loss"] = move != chosen and delta == 0 and loss > 0
        row[name + "_tie"] = len(candidates[name]) > 1
        row[name + "_better"] = delta > 0
        row[name + "_worse"] = delta < 0
        row[name + "_severe"] = delta == -2
        row[name + "_loss"] = loss - delta
    return row, selected


def inputs(records):
    hashes = {
        name: h
        for h, name in (
            l.split("  ", 1)
            for l in (SOURCE / "records.sha256").read_text().splitlines()
        )
    }
    paths = [
        records / name
        for name in ("input/development.txt", "exact/p5.txt", "audit/replies.jsonl.gz")
    ]
    for file in paths:
        with file.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == hashes[file.relative_to(records).as_posix()],
                f"wrong record {file.name}",
            )
    roots = [
        tuple(map(int, line.split())) for line in paths[0].read_text().splitlines()
    ]
    labels = solution.reference(
        roots, boards.legal, paths[1].read_text().splitlines()[42:]
    )
    expected = {}
    with gzip.open(paths[2], "rt") as stream:
        ready = json.loads(next(stream))
        require(
            ready["roots"] == 128 and ready["math"] == "winograd", "unexpected panel"
        )
        for line in stream:
            row = json.loads(line, object_pairs_hook=check.unique)
            if row["mode"] == "queue" and row["n"] == 32:
                req = order.Request("queue", row["budget"], row["start"], 32, "audit")
                check.verify(row, req, roots, labels, expected)
    require(
        set(expected) == set(product(("queue",), BUDGETS, range(0, 128, 32), (32,))),
        "wrong queue grid",
    )
    return roots, labels, expected


def collect(records, example=None):
    roots, labels, expected = inputs(records)
    groups = defaultdict(Counter)
    for (_, budget, start, n), row in expected.items():
        for lane in range(n):
            index = start + lane
            root, truth = roots[index], labels[index]
            out = check.columns(row, lane)
            q, pi = scores(root, out, truth)
            events = transition.events([w[lane] for w in row["trace"]])
            bounds = evidence(root, events)
            terminals = sum(e[2] for e in events.values())
            action = out["action"][0]
            visits = out["visits"]
            part, reads = diagnose(truth, visits, action, q, pi, bounds, terminals)
            part["white"] = root[2]
            part["white_nonflat"] = root[2] and part["nonflat"]
            groups[4 if index < 64 else 8, budget].update(part)
            if index == example:
                print(
                    "root",
                    index,
                    "mover",
                    root[2],
                    "budget",
                    budget,
                    "recorded",
                    action,
                    reads,
                )
                print("move visits Q policy WDL interval")
                for a in sorted(truth):
                    print(a, visits[a], q[a], pi[a], truth[a], bounds[a])
    remaining = set(groups)
    with (SOURCE / "quality.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["n"] == "32" and r["mode"] == "queue":
                key = int(r["empty"]), int(r["budget"])
                require(key in remaining, "unexpected baseline cell")
                remaining.remove(key)
                g = groups[key]
                require(
                    g["roots"] == int(r["roots"]) == 64
                    and g["loss"] == float(r["regret"]) * 64
                    and g["mistakes"] == 64 - int(r["optimal"])
                    and g["severe"] == int(r["severe"]),
                    "baseline mismatch",
                )
    require(not remaining, "incomplete baseline")
    return groups


def tables(groups):
    """Produce only aggregate rows. Each stage has the same 64 roots at both budgets."""
    formats = (
        (
            "Mixed | Tied | Misses | Severe | Loss | Unseen | Outside Two | Runner-Up | Within Leaders",
            "nonflat tied mistakes severe loss coverage outside runner within",
        ),
        (
            "Leader Q Changes | Q Changes | Mode Changes | Q Loss | Mode Loss | Q Worse | Mode Worse",
            "lead_q_change q_change mode_change q_loss mode_loss q_worse mode_worse",
        ),
        (
            "Terminal Roots | Misses There | Certified | Refuted | Fixed Moves | Q Outside",
            "terminal terminal_miss certified refuted fixed q_outside",
        ),
    )
    for header, fields in formats:
        keys = fields.split()
        lines = [f"| Empty | Visits | {header} |", "|" + " ---: |" * (len(keys) + 2)]
        for (empty, visits), counts in sorted(groups.items()):
            values = (empty, visits, *(counts[k] for k in keys))
            lines.append("| " + " | ".join(map(str, values)) + " |")
        yield "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--root", type=int, help="show one board at both budgets")
    parser.add_argument(
        "--check", action="store_true", help="compare each table with README.md"
    )
    args = parser.parse_args()
    if args.root is not None and args.root not in range(128):
        parser.error("root must be in 0..127")
    groups = collect(args.records, args.root)
    for table in tables(groups):
        if args.check:
            require(
                table in (HERE / "README.md").read_text(), "aggregate table mismatch"
            )
        else:
            print(table + "\n")
    if args.check:
        print("Verified the three aggregate tables.")
    else:
        print("Totals across both budgets")
        total = Counter()
        for cell in groups.values():
            total.update(cell)
        print(json.dumps(dict(total), sort_keys=True))


if __name__ == "__main__":
    main()
