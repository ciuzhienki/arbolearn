# usage: python3 -BS dispatch.py --records DIR
"""Post hoc Bridge execution costs for two already frozen policies."""

import argparse
import csv
import hashlib
import itertools
import lzma
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from renewal import renewal

HERE = Path(__file__).resolve().parent
PANELS = {"blind1": 24000, "blind2": 28000}
BANDS = {2: "rare", 3: "delayed"}
BUDGETS = (96, 192)
POLICIES = ("Primitive", "Force", "Suffix", "Interrupt")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compile_runs(policy):
    """Encode k fast steps followed by command a as 4*k + a in one byte."""
    require(len(policy) == 18 and set(policy) <= set("0123"), "invalid policy")
    plan = bytearray(map(int, policy))
    for i in range(16, -1, -1):
        if plan[i] == 1 and plan[i + 1] % 4 in (1, 3):
            plan[i] = plan[i + 1] + 4
    return bytes(plan)


def command(code):
    return 1 if code >= 4 else code


def continuation(code, state, successor):
    """Called only after handling falls, termination, horizon, and skill release."""
    if code == 3:
        return 3
    if code in (0, 2):
        return code if successor == state else None
    if code >= 4 and successor == state + 1:
        return code - 4
    return None


def evaluate(policy, hazard, horizon=64):
    """Use probabilities only to integrate the frozen plan from reset."""
    plan = compile_runs(policy)
    require(0 <= hazard <= 1 and horizon > 0, "invalid evaluation")
    live = {(0, None, False): 1.0}
    lookups = inside = repeats = checks = hits = steps = falls = goal = 0.0
    repeat_checks = 0.0
    for t in range(horizon):
        future = defaultdict(float)
        for (s, cached, active), mass in live.items():
            code = plan[s] if cached is None else cached
            action = command(code)
            # Compare with the original policy on every reachable branch.
            require(action == (3 if active else int(policy[s])), "changed command")
            steps += mass
            if active:
                inside += mass
            elif cached is None:
                lookups += mass
            else:
                hits += mass
                if action in (0, 2):
                    repeats += mass

            lost = mass * hazard if action in (1, 3) and s >= 15 else 0.0
            stay = mass * (2 / 3) if action == 0 else mass if action == 2 else 0.0
            if lost:
                falls += lost
                future[0, None, False] += lost
            for dest, amount in ((s, stay), (s + 1, mass - stay - lost)):
                if not amount:
                    continue
                if dest == 18:
                    goal += amount
                elif t + 1 < horizon:
                    if code not in (1, 3):
                        checks += amount
                    if code in (0, 2):
                        repeat_checks += amount
                    saved = continuation(code, s, dest)
                    future[dest, saved, action == 3] += amount
                else:
                    future[dest, None, False] += amount
        live = future
        if not live:
            break
    require(abs(goal + sum(live.values()) - 1) < 1e-10, "missing probability")
    require(abs(steps - inside - hits - lookups) < 1e-9, "step accounting")
    require(checks + 1e-9 >= hits >= repeats, "unpaid check")
    original = lookups + hits
    return (
        -steps - 99 * falls,
        goal,
        original,
        original - repeats,
        lookups,
        repeat_checks,
        checks,
        inside,
    )


def observations(path, start, expected, count=3072):
    checksum = hashlib.sha256()
    with lzma.open(path, "rb") as reader:

        def take(tag):
            line = reader.readline()
            checksum.update(line)
            require(line.startswith(tag + b","), f"missing {tag.decode()} row")
            return line.rstrip().split(b",")

        for index, band, budget in itertools.product(
            range(start, start + count), BANDS, BUDGETS
        ):
            _, draw, law, cap, probability, setup = take(b"case")
            require(
                tuple(map(int, (draw, law, cap, setup))) == (index, band, budget, 432),
                "unexpected draw or cost",
            )
            for tag in (b"setup", b"calls", b"evidence"):
                take(tag)
            for name in POLICIES:
                _, method, moves, reward, goal, fall, repeat, *_ = take(b"policy")
                require(method.decode() == name, "policy order")
                if name in ("Primitive", "Suffix"):
                    values = evaluate(moves.decode(), float(probability))
                    other = renewal(moves.decode(), float(probability))
                    require(
                        all(
                            abs(x - y) < 1e-8
                            for x, y in zip(values, other, strict=True)
                        ),
                        "renewal calculation disagrees",
                    )
                    steps = -float(reward) - 99 * (float(fall) + float(repeat))
                    require(abs(values[2] + values[7] - steps) < 1e-8, "changed length")
                    require(
                        abs(values[0] - float(reward)) < 1e-8
                        and abs(values[1] - float(goal)) < 1e-8,
                        "changed return or completion",
                    )
                    yield (BANDS[band], budget, name), values
        require(not reader.read(1), "extra record")
    require(checksum.hexdigest() == expected, "different observations")


def report(folder):
    baseline = {}
    with (HERE.parent / "matrix.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            baseline[row["panel"], row["band"], int(row["cap"]), row["policy"]] = row
    sums = (HERE.parent / "records.sha256").read_text().splitlines()
    sha = {name: digest for digest, name in map(str.split, sums)}
    cells = defaultdict(list)
    for panel, start in PANELS.items():
        for key, obs in observations(
            folder / f"{panel}.csv.xz", start, sha[f"{panel}.csv"]
        ):
            cells[panel, *key].append(obs)
            cells["both", *key].append(obs)

    yield (
        "panel\tband\tcap\tpolicy\tn\toriginal\trepeat\trun\trepeat_checks\trun_checks"
        "\tinside\trepeat_break_even\trun_break_even\trun_misses\tchecks_plus_inside\tcompile_entries"
    )
    require(len(cells) == 24, "missing comparison")
    for key, rows in sorted(cells.items()):
        reference = baseline[key]
        require(len(rows) == int(reference["n"]), "missing policies")
        means = list(map(fmean, zip(*rows, strict=True)))
        for i, label in ((0, "return"), (1, "goal"), (2, "lookups"), (7, "inside")):
            require(abs(means[i] - float(reference[label])) < 1e-8, f"changed {label}")
        original, repeat, run, repeat_checks, checks, inside = means[2:]
        require(checks >= repeat_checks > 0, "no comparisons in this panel")
        repeat_ratio = (original - repeat) / repeat_checks
        ratio = (original - run) / checks
        misses = checks - (original - run)
        counters = (*means[2:], repeat_ratio, ratio, misses, checks + inside)
        yield "\t".join(
            [
                *map(str, key),
                str(len(rows)),
                *(f"{x:.9f}" for x in counters),
                "18",
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    print("\n".join(report(args.records)))
