"""Recreate the exploratory screen from source and, optionally, one frozen MLP."""

import argparse
import hashlib
import runpy
import subprocess
import tempfile
from collections import defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from build import HERE, PARALLEL, ROOT, build

FIXED = ["T16", "T4", "R16", "R4", "U16", "V16", "P16", "Q16", "M16", "M4", "W16", "W4"]
EXTRA = ["G16", "U4", "V4", "P4", "Q4"]
PROBES = ["X16", "C16", "S16", "H16"]
WEIGHTS = "58f985dab57f0dfba0292f2262b820323d9d66a93d3dcf3369d869497067ef27"
BACKUPS = HERE.parent / "backups"
study = SimpleNamespace(**runpy.run_path(str(BACKUPS / "study.py")))
maps = runpy.run_path(str(PARALLEL / "fronts/replay.py"))


def delivery():
    plans = study.plans(BACKUPS / "reveals.json")
    return {
        u.index: u
        for _, shard in [next(plans), next(plans)]
        for u in shard
        if u.task == "R"
    }


def lookahead(target, prices):
    def estimate(first):
        sent, cost = first, first * (first + prices[0])
        for left in range(7, 0, -1):
            a = min(7, (max(target - sent, 0) + left - 1) // left)
            cost += a * (a + prices[-left])
            sent += a
        return 28 * min(sent, target) - cost

    return max(range(8), key=estimate)


@cache
def route(seed, p, v):
    target, prices = study.world(seed)
    labels = study.delivery(target, prices)
    z = ((target if p else 56 - target) + 7) // 8
    return list(labels.values()), z, lookahead(target if v else 56 - target, prices)


@cache
def game(width, j):
    return maps["Map"](width, 0xD2100000 + width * 1024 + j)


def decode(fields, units):
    if fields[0] == "R":
        i, p, v, b = map(int, fields[1:5])
        labels, z, a = route(units[i].seed, p, v)
        triples = [list(map(int, item.split(":"))) for item in fields[5:]]
        acts, rows, moves = zip(*triples, strict=True)
        assert all(0 < n <= b + 1 for n in rows)
        assert all(n <= m <= 8 * n for n, m in zip(rows, moves, strict=True))
        fixed = FIXED + EXTRA
        names = fixed + PROBES
        calls = dict(zip(names, zip(rows, moves, strict=True), strict=True))
        prefix = "R", i
    else:
        w, j, i, p, v, b = map(int, fields[:6])
        assert w in (4, 32) and 0 <= i < 32 and 0 <= j < 4
        state = (319 * i + 17 + j * 257) % maps["ROOTS"][w]
        labels = game(w, j).q[state]
        assert labels == list(map(int, fields[6].split(",")))
        z, a, *acts = map(int, fields[7:])
        fixed = FIXED
        names = fixed + PROBES
        calls = dict.fromkeys(names, (b + 1, 0))
        prefix = "Tag" if w == 4 else "Stations", j * 32 + i
    assert all(0 <= choice < len(labels) for choice in [z, a, *acts])
    choices = dict(zip(["Z", "A", *names], [z, a, *acts], strict=True))
    regrets = {name: max(labels) - labels[choice] for name, choice in choices.items()}
    return (*prefix, p, v, b), choices, regrets, calls


def report(text, units, neural):
    seen = set()
    groups = defaultdict(list)
    worlds = set()
    for line in text.splitlines():
        if line.startswith("labels "):
            _, i, info = line.split()
            study.labels_and_prior(units[int(i)], info, worlds)
            continue
        key, actions, regrets, calls = decode(line.split(), units)
        name, _i, p, v, b = key
        assert key not in seen and p in (0, 1) and v in (0, 1) and b in (32, 128)
        seen.add(key)
        groups[name, p, v, b].append((actions, regrets, calls))
    assert len(worlds) == 48
    assert len(groups) == (24 if neural else 20)
    print("task prior leaf B n Z A best name T16 T4 M16 W16 X16 C16 S16 H16")
    detail = []
    for (name, p, v, b), group in sorted(groups.items()):
        assert len(group) == (48 if name == "R" else 128)
        assert name != "Stations" or neural or not v
        levels = {m: sum(r[m] for _, r, _ in group) for m in group[0][1]}
        best = min(FIXED + (EXTRA if name == "R" else []), key=levels.get)
        show = ["T16", "T4", "M16", "W16", *PROBES]
        print(
            name,
            p,
            v,
            b,
            len(group),
            levels["Z"],
            levels["A"],
            levels[best],
            best,
            *(levels[m] for m in show),
        )
        for m in ["X16", "C16"]:
            d = [r[m] - r["T16"] for _, r, _ in group]
            changes = sum(a[m] != a["T16"] for a, _, _ in group)
            costs = [
                sum(c[code][axis] for _, _, c in group)
                for axis in (0, 1)
                for code in ("T16", m)
            ]
            limit = 28 if name == "R" else 4
            detail.append(
                (
                    name,
                    p,
                    v,
                    b,
                    m,
                    changes,
                    sum(x < 0 for x in d),
                    sum(x > 0 for x in d),
                    sum(x >= limit for x in d),
                    max(d),
                    *costs,
                )
            )
    print(
        "task prior leaf B rule changes better worse severe max_excess T_rows rows T_rollout rollout"
    )
    for line in detail:
        print(*line)


def screen(binary, weights):
    units = delivery()
    assert sorted(units) == list(range(48))
    keys = "".join(f"{u.index} {u.seed} {u.play}\n" for u in units.values())
    cmd = [binary, " ".join(FIXED + PROBES), " ".join(FIXED + EXTRA + PROBES)]
    if weights:
        cmd.append(weights)
    result = subprocess.run(
        cmd, input=keys, text=True, stdout=subprocess.PIPE, check=True
    )
    report(result.stdout, units, bool(weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--examples", action="store_true", help="only run reachable counterexamples"
    )
    parser.add_argument("--lint", action="store_true")
    parser.add_argument(
        "--library", type=Path, default=ROOT, help="library checkout for the examples"
    )
    parser.add_argument("--weights", type=Path, help="frozen Stations model")
    args = parser.parse_args()
    if (
        args.weights
        and hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHTS
    ):
        parser.error("wrong Stations model digest")
    if args.examples and args.weights:
        parser.error("examples have no model dependency")
    if not args.examples and args.library != ROOT:
        parser.error("only examples accept a separate library revision")
    if not __debug__:
        parser.error("assertions required")
    lab = ROOT / "archives/lab"
    lab.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=lab) as work:
        program = build(Path(work), args.lint, library=args.library)
        if args.examples:
            subprocess.run([program], check=True)
            print("Reachable counterexamples passed.")
        else:
            screen(program, args.weights)
