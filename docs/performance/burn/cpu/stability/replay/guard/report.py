"""Verify and report the fixed replay-guard panel. Run from the repository root."""

import argparse
import csv
import hashlib
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "crates/device/bench"))
from _regression.paired import apply_holm, sign_probability

TASKS = ("lake", "inventory", "cliff")
STEPS = (35, 128, 512)
OUTCOMES = ("mean", "start")
ARMS = ("direct", "search", "single", "split", "held", "pooled")
PRIMARY = (
    ("split", "search"),
    ("split", "direct"),
    ("held", "pooled"),
    ("held", "direct"),
)
OTHERS = (
    ("held", "search"),
    ("pooled", "search"),
    ("single", "search"),
    ("single", "direct"),
    ("split", "single"),
    ("held", "single"),
    ("held", "split"),
    ("search", "direct"),
    ("pooled", "direct"),
    *((a, "initial") for a in ARMS),
)
FIXED = {
    "batch": 17,
    "boundary": "fit",
    "engine": "burn",
    "gamma": 0.95,
    "hidden": 31,
    "inference": "resident",
    "method": "double",
    "rate": 0.004,
    "steps": 512,
    "sync": 8,
}
TOL = 1e-9
HERE = Path(__file__).resolve().parent
ARCHIVE = {
    "panel.csv": "13a80a2403f51e7503cc02d70a02f93eebf77c16829c5da0741102579392e2d9",
    "policies.csv": "6fd2892f8e9757fbe4832958a446ece00077d0f4e6e415aee561ba544a7901ea",
}


def sign(value):
    return (value > TOL) - (value < -TOL)


def require(ok, key, reason):
    if not ok:
        raise ValueError(f"{key} {reason}")


def grid(pilot):
    if pilot:
        return {41: ((41,), 43)}
    return {4502100 + i: ((4502100 + i, 5502100 + i), 6502100 + i) for i in range(32)}


def legal(task, policy):
    if (
        not isinstance(policy, list)
        or len(policy) != {"lake": 16, "cliff": 48, "inventory": 13}[task]
    ):
        return False
    for s, a in enumerate(policy):
        if (task == "lake" and s in (5, 7, 11, 12, 15)) or (task == "cliff" and s > 36):
            if a is not None:
                return False
        elif type(a) is not int or not 0 <= a <= (
            min(4, 12 - s) if task == "inventory" else 3
        ):
            return False
    return True


def same(a, b):
    return all(abs(a[name] - b[name]) <= TOL for name in OUTCOMES)


def records(path):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        spec = row["spec"]
        yield (spec["task"], spec["seed"], row["model_seed"]), row


def validate(key, arms, cache):
    require(set(arms) == set(ARMS) | {"initial"}, key, "wrong arm set")
    task = key[0]
    policies = {}
    for arm, outcome in arms.items():
        policy = outcome["policy"]
        require(legal(task, policy), key, f"illegal policy for {arm}")
        require(
            all(
                type(outcome[k]) in (int, float) and math.isfinite(outcome[k])
                for k in OUTCOMES
            ),
            key,
            f"non-finite {arm}",
        )
        first = cache.setdefault((task, tuple(policy)), outcome)
        require(same(first, outcome), key, f"inconsistent returns for {arm}")
        policies[arm] = policy
    for direct, search, single, split, held in zip(
        *(policies[k] for k in ARMS[:-1]), strict=True
    ):
        require(
            all(a in (direct, search) for a in (single, split, held)),
            key,
            "invalid proposal",
        )
        require(held in (direct, single), key, "held bypassed full check")
    if task == "cliff":
        require(
            policies["single"] == policies["split"] == policies["held"],
            key,
            "deterministic guard mismatch",
        )
        require(
            policies["search"] == policies["pooled"],
            key,
            "deterministic pooling mismatch",
        )


def panel(path, seeds, reference=None):
    expected = {
        (t, d, m) for t in TASKS for d, (models, _) in seeds.items() for m in models
    }
    baseline = {}
    if reference:
        for key, row in records(reference):
            if row["arm"] == "double":
                require(key not in baseline, key, "duplicate reference")
                baseline[key] = row
        require(set(baseline) == expected, reference, "missing or unexpected reference")
    checked = {}
    score_cache = {}
    for key, row in records(path):
        require(key in expected, key, "unexpected or duplicate trajectory")
        expected.remove(key)
        task, data, _ = key
        require(
            row["spec"] == dict(FIXED, seed=data, task=task) and row["arm"] == "double",
            key,
            "wrong setup",
        )
        require(row["holdout_seed"] == seeds[data][1], key, "wrong held sample")
        if reference:
            original = baseline[key]
            require(
                row["policy"] == original["policy"]
                and same(row["initial"], original["initial"]),
                key,
                "initial baseline changed",
            )
        initial = dict(row["initial"], policy=row["policy"])
        for i, (steps, point) in enumerate(zip(STEPS, row["checkpoints"], strict=True)):
            point_key = (*key, steps)
            require(
                point["steps"] == steps and set(point["policies"]) == set(ARMS),
                point_key,
                "wrong checkpoint",
            )
            arms = dict(point["policies"], initial=initial)
            validate(point_key, arms, score_cache)
            if reference:
                old = original["checkpoints"][i]
                require(
                    old["steps"] == steps
                    and arms["direct"]["policy"] == old["policy"]
                    and same(arms["direct"], old["quality"])
                    and same(arms["search"], old["observed_step"]),
                    point_key,
                    "ordinary readout changed",
                )
            checked[point_key] = arms
    require(not expected, path, f"missing {len(expected)} trajectories")
    return dict(sorted(checked.items()))


def compact(data, seeds):
    """Intern repeated score records. Keep the exact binary64 round trips."""
    table = {}
    visits = []
    for (task, d, m, steps), arms in data.items():
        case = {
            "task": task,
            "data": d,
            "model": m,
            "holdout": seeds[d][1],
            "steps": steps,
        }
        for arm in ("initial", *ARMS):
            row = arms[arm]
            policy = "a" + "".join("-" if a is None else str(a) for a in row["policy"])
            key = (task, policy, row["mean"], row["start"])
            case[arm] = table.setdefault(key, len(table))
        visits.append(case)
    policies = [
        {"id": n, "task": t, "policy": p, "mean": mean, "start": start}
        for (t, p, mean, start), n in table.items()
    ]
    return visits, policies


def archived():
    """Reload the two tables and check the fixed experiment grid."""
    seeds = grid(False)
    expected = {
        (task, d, m, h, step)
        for task in TASKS
        for d, (models, h) in seeds.items()
        for m in models
        for step in STEPS
    }
    policies = {}
    data = {}
    cache = {}
    for name, digest in ARCHIVE.items():
        require(
            hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest,
            name,
            "digest mismatch",
        )
    with (HERE / "policies.csv").open() as stream:
        for row in csv.DictReader(stream):
            policy = [
                None if c == "-" else int(c) for c in row["policy"].removeprefix("a")
            ]
            policies[row["task"], row["id"]] = {
                "policy": policy,
                "mean": float(row["mean"]),
                "start": float(row["start"]),
            }
    with (HERE / "panel.csv").open() as stream:
        for row in csv.DictReader(stream):
            t = row["task"]
            d, m, h, n = (int(row[k]) for k in ("data", "model", "holdout", "steps"))
            expected.remove((t, d, m, h, n))
            arms = {arm: policies[t, row[arm]] for arm in ("initial", *ARMS)}
            validate((t, d, m, n), arms, cache)
            data[t, d, m, n] = arms
    require(not expected, HERE, "missing panel rows")
    return data


def examples(path):
    seeds = {4502100: ((5502100,), 6502100), 4502101: ((4502101,), 6502101)}
    actual = panel(path, seeds)
    saved = archived()
    for key, arm, base in (
        (("inventory", 4502100, 5502100, 128), "held", "direct"),
        (("cliff", 4502101, 4502101, 512), "search", "direct"),
    ):
        for name, row in actual[key].items():
            original = saved[key][name]
            require(
                row["policy"] == original["policy"] and same(row, original),
                key,
                f"{name} differs from archive",
            )
        case = actual[key]
        require(
            case[arm]["start"] + TOL < case[base]["start"], key, "expected loss absent"
        )
        print(key, arm, "reset loss", case[arm]["start"] - case[base]["start"])


def changes(case, arm, base="direct"):
    return sum(
        x != y for x, y in zip(case[arm]["policy"], case[base]["policy"], strict=True)
    )


def decisions(data):
    for task in TASKS:
        for step in STEPS:
            points = [
                case for (t, _, _, n), case in data.items() if (t, n) == (task, step)
            ]
            yield dict(
                task=task,
                steps=step,
                fits=len(points),
                live_states=sum(
                    sum(a is not None for a in p["direct"]["policy"]) for p in points
                ),
                **{
                    f"{arm}_vs_direct": sum(changes(p, arm) for p in points)
                    for arm in ARMS[1:]
                },
                pooled_vs_search=sum(changes(p, "pooled", "search") for p in points),
                held_vs_single=sum(changes(p, "held", "single") for p in points),
                split_vs_single=sum(changes(p, "split", "single") for p in points),
            )


def primary(data, seeds, pairs=PRIMARY):
    tests = {}
    votes = []
    results = []
    for arm, base in pairs:
        paired = {}
        tests[f"{arm}-{base}"] = {"paired": paired}
        for outcome in OUTCOMES:
            counts = defaultdict(list)
            for (_, d, _, _), point in data.items():
                counts[d].append(sign(point[arm][outcome] - point[base][outcome]))
            sums = []
            for d in seeds:
                cases = counts[d]
                require(len(cases) == 18, d, "incomplete seed cluster")
                sums.append(sum(cases))
                votes.append(
                    {
                        "arm": arm,
                        "base": base,
                        "outcome": outcome,
                        "data": d,
                        "wins": cases.count(1),
                        "losses": cases.count(-1),
                        "ties": cases.count(0),
                        "vote_sum": sum(cases),
                    }
                )
            wins = sum(v > 0 for v in sums)
            losses = sum(v < 0 for v in sums)
            paired[outcome] = {
                "arm": arm,
                "base": base,
                "outcome": outcome,
                "seed_wins": wins,
                "seed_losses": losses,
                "seed_ties": sums.count(0),
                "case_wins": sum(q.count(1) for q in counts.values()),
                "case_losses": sum(q.count(-1) for q in counts.values()),
                "case_ties": sum(q.count(0) for q in counts.values()),
                "p": sign_probability(wins, wins + losses) if wins + losses else 1.0,
            }
            results.append(paired[outcome])
    apply_holm(tests)
    for row in results:
        row["supports_more_wins"] = row.pop("regression")
    return results, votes


def descriptive(data, seeds, pairs=PRIMARY + OTHERS):
    for task in TASKS:
        for step in STEPS:
            points = {
                (d, m): case
                for (t, d, m, n), case in data.items()
                if (t, n) == (task, step)
            }
            for arm, base in pairs:
                for metric in OUTCOMES:
                    delta = {
                        k: x[arm][metric] - x[base][metric] for k, x in points.items()
                    }
                    grouped = [
                        st.fmean(delta[d, m] for m in models)
                        for d, (models, _) in seeds.items()
                    ]
                    worst = min(delta, key=delta.get)
                    yield {
                        "task": task,
                        "steps": step,
                        "arm": arm,
                        "base": base,
                        "outcome": metric,
                        "arm_mean": st.fmean(x[arm][metric] for x in points.values()),
                        "base_mean": st.fmean(x[base][metric] for x in points.values()),
                        "delta": st.fmean(grouped),
                        "seed_se": st.stdev(grouped) / math.sqrt(len(grouped))
                        if len(grouped) > 1
                        else "",
                        "seed_wins": sum(sign(v) > 0 for v in grouped),
                        "seed_losses": sum(sign(v) < 0 for v in grouped),
                        "case_wins": sum(sign(v) > 0 for v in delta.values()),
                        "case_losses": sum(sign(v) < 0 for v in delta.values()),
                        "worst": delta[worst],
                        "worst_data": worst[0],
                        "worst_model": worst[1],
                    }


def write(out, name, rows):
    rows = list(rows)
    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path, help="JSON lines from the Rust experiment"
    )
    parser.add_argument(
        "--out", type=Path, help="output folder for tables and contrasts"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--pilot",
        metavar="REFERENCE",
        type=Path,
        help="compare with the original seed-41 study",
    )
    mode.add_argument(
        "--examples",
        action="store_true",
        help="check only the two published failure cases",
    )
    args = parser.parse_args()
    if (args.pilot or args.examples) and (args.input is None or args.out):
        parser.error("pilot and example checks require input and do not export tables")
    if args.examples:
        examples(args.input)
        return
    seeds = grid(bool(args.pilot))
    data = panel(args.input, seeds, args.pilot) if args.input else archived()
    print(f"Verified {len(data)} checkpoints across {len(seeds)} replay seeds")
    if args.pilot:
        return
    results, votes = primary(data, seeds)
    for row in results:
        print(
            row["arm"],
            row["base"],
            row["outcome"],
            row["seed_wins"],
            row["seed_losses"],
            row["seed_ties"],
            row["holm_p"],
        )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        visits, policies = compact(data, seeds)
        write(args.out, "panel", visits)
        write(args.out, "policies", policies)
        write(args.out, "primary", results)
        write(args.out, "votes", votes)
        write(args.out, "summary", descriptive(data, seeds))
        write(args.out, "decisions", decisions(data))


if __name__ == "__main__":
    main()
