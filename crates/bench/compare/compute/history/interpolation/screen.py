# usage: screen.py (--history DIR | --rebuild DIR) [--export FILE]
"""Check variation on previously collected training contexts before fitting new models."""

import argparse
import csv
import gzip
import hashlib
import math
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE), str(BASE / "shrink")]
import collect
import data
import oracle
import records
import review
from records import FIXED, digest, manifest, require

OLD = ("development", "validation")
INPUTS = (
    *records.SOURCES,
    "source.sha256",
    "seeds.tsv",
    "records.sha256",
    "payload.tsv",
    "selected.tsv",
    "development.tsv",
    "validation.tsv",
    "shrink/data.py",
    "interpolation/protocol.md",
    "interpolation/screen.py",
    "interpolation/test_screen.py",
)


def choose(values, anchor):
    best = max(values)
    return (
        anchor
        if best - values[anchor] <= 1e-10
        else next(i for i, v in enumerate(values) if best - v <= 1e-10)
    )


def solve(table, policy=None):
    values = [0.0] * 30
    q = [0.0] * 90
    for s in reversed(range(30)):
        low = s // 2 * 2 + 2
        for a in range(3):
            i = 3 * s + a
            reward, p = table[i]
            q[i] = reward
            if s % 6 < 4:
                q[i] += 0.95 * ((1 - p) * values[low] + p * values[low + 1])
        values[s] = (
            max(q[3 * s : 3 * s + 3]) if policy is None else q[3 * s + policy[s]]
        )
    return math.fsum(values) / 30, q


def interpolate(q):
    return tuple((a + b) / 2 for a, b in zip(q[:72], q[18:], strict=True))


def simulate(task, replay, budget):
    """Regenerate the sampled state-action outcomes independently from a stored replay seed."""
    require(task in ("dispatch", "reserve") and budget > 0, "invalid source or budget")
    table = []
    for i in range(90):
        s, a = divmod(i, 3)
        t = s // 2 % 3
        p, _ = oracle.law(task, s, a)
        hits = sum(data.draw(replay, j) < p for j in range(i, 90 * budget, 90))
        observed = hits / budget
        good = s % 2
        x = oracle.CONTEXTS[s // 6] / 16
        if task == "dispatch":
            reward = (
                (1 + 0.15 * t) * observed - 0.08 * a * a - 0.06 * a - 0.08 * (1 - good)
            )
        else:
            reward = (
                (0.14 + 0.055 * x) * a
                - 0.03 * a * (a - 1)
                + 0.38 * good
                - (1 - observed) * (0.25 + 0.25 * t)
            )
        table.append((reward, observed if t < 2 else 0.0))
    return table


def count(fits, anchor):
    require(len(fits) == 64, "incomplete screen")
    both = exchange = 0
    for (i, a), (j, b) in zip(fits[::2], fits[1::2], strict=True):
        both += all(
            max(abs(a[i] - a[k]), abs(b[j] - b[k])) > 0.0005 for k in (anchor, 0)
        )
        exchange += abs(((a[i] - a[j]) + (b[j] - b[i])) / 2) > 0.0005
    return both, exchange


def passes(counts):
    return len(counts) == 4 and all(min(pair) >= 6 for pair in counts)


def screen(folder, rebuild=False):
    records.source()
    require(
        (HERE / "screen.sha256").read_text() == manifest(BASE, INPUTS),
        "changed screening code",
    )
    seeds = records.roots(BASE / "seeds.tsv")
    if rebuild:
        folder.mkdir(parents=True, exist_ok=True)
        require(not any(folder.iterdir()), "rebuild requires an empty directory")
        with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
            worker = Path(scratch).resolve() / "history"
            subprocess.run(
                ["rustc", *collect.FLAGS, "history.rs", "-o", worker],
                cwd=BASE,
                check=True,
            )
            for name in OLD:
                collect.panel(worker, folder, name, 1, seeds[name])
    compressed = {
        name: h
        for h, name in (
            line.split() for line in (BASE / "records.sha256").read_text().splitlines()
        )
    }
    with (BASE / "payload.tsv").open() as file:
        payload = {row["panel"]: row for row in csv.DictReader(file, delimiter="\t")}
    groups = defaultdict(list)
    choices = None
    for name in OLD:
        path = folder / f"{name}.bin.gz"
        if not rebuild:
            require(digest(path) == compressed[path.name], "previous archive changed")
        raw = gzip.decompress(path.read_bytes())
        require(
            len(raw) == int(payload[name]["bytes"])
            and hashlib.sha256(raw).hexdigest() == payload[name]["sha256"],
            "previous observations changed",
        )
        scores, _, _ = review.groups(folder, seeds, (name,))
        if name == "development":
            choices = review.select(scores)
            require(
                review.controls(choices) == (BASE / "selected.tsv").read_text(),
                "fixed choices changed",
            )
        require(choices is not None, "development must precede validation")
        require(
            review.text(review.matrix(scores, choices))
            == (BASE / f"{name}.tsv").read_text(),
            f"previous {name} changed",
        )
        fits = records.read_panel(folder, name, seeds[name])
        for short, long in zip(fits, fits, strict=True):
            require(
                short.job == long.job
                and short.loss == long.loss
                and (short.budget, long.budget) == records.BUDGETS,
                "unpaired fits",
            )
            if short.loss != "huber":
                continue
            require(
                short.models[4::2] == long.models[:3],
                "different models at common checkpoints",
            )
            for fit in (short, long):
                key = fit.job.task, fit.budget
                table = simulate(fit.job.task, fit.job.replay, fit.budget)
                policies = [data.policy(fit.scores[k]) for k in FIXED]
                anchor = FIXED.index(choices[key][1])
                selected = choose([solve(table, p)[0] for p in policies], anchor)
                rows = oracle.table(fit.job.task, "seeds")
                returns = tuple(
                    math.fsum(oracle.start_values(p, rows)) / 30 for p in policies
                )
                groups[key].append((selected, returns))
    counts = [count(v, FIXED.index(choices[k][1])) for k, v in groups.items()]
    result = data.text(
        [
            ("task", "budget", "fixed", "clusters", "both", "exchange"),
            *((*k, choices[k][1], 32, *v) for k, v in zip(groups, counts, strict=True)),
        ]
    )
    return passes(counts), result


def main():
    parser = argparse.ArgumentParser(
        usage="screen.py (--history DIR | --rebuild DIR) [--export FILE]"
    )
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--history", type=Path)
    arg.add_argument("--rebuild", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    try:
        proceed, result = screen(args.history or args.rebuild, args.rebuild is not None)
        if args.export:
            with args.export.open("x") as out:
                out.write(result)
        else:
            require(
                (HERE / "screen.tsv").read_text() == result, "changed screening result"
            )
    except (ValueError, OSError, EOFError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(
        "Screen passed." if proceed else "Screen stopped the study before new training."
    )


if __name__ == "__main__":
    main()
