"""Check and reproduce the committed-policy experiment from the repository root."""

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import report

MODELS = ("original", "pooled", "oracle")
ARMS = ("commit", "frozen", "fresh", "veto", "checked", "frozen_first", "fresh_first")
COLUMNS = tuple(f"{m}_{arm}" for m in MODELS for arm in ARMS)
PRIMARY = tuple((f"{m}_fresh", f"{m}_frozen") for m in MODELS[:2])
CONTRASTS = tuple(
    (f"{m}_{a}", f"{m}_{b}")
    for m in MODELS
    for a, b in (
        *((arm, "commit") for arm in ARMS[1:]),
        ("fresh", "frozen"),
        ("fresh", "veto"),
        ("fresh", "fresh_first"),
        ("frozen", "frozen_first"),
    )
)
ARCHIVE = {
    "panel.csv": "477b7adfe9d94cb260db90287e68aa1bbe45081c0bb9e8a1ad6a0d80d8583a36",
    "policies.csv": "78aa60243a5426fa0b6ae3f1e012c0b4b32695b9c5ad8cb450d4a4b3215c9b4a",
}


def seeds(discovery):
    if discovery:
        return report.grid(False)
    return {7502100 + i: ((7502100 + i, 8502100 + i), 9502100 + i) for i in range(32)}


def check_policy(key, direct, search, scores, cache):
    task = key[0]
    for policy in (direct, search):
        report.require(report.legal(task, policy), key, "illegal proposal")
    for col, row in scores.items():
        policy = row["policy"]
        report.require(report.legal(task, policy), key, f"illegal {col}")
        report.require(
            all(
                type(row[k]) in (int, float) and math.isfinite(row[k])
                for k in report.OUTCOMES
            ),
            key,
            f"invalid {col}",
        )
        old = cache.setdefault((task, tuple(policy)), row)
        report.require(report.same(old, row), key, f"inconsistent {col}")
    for m in MODELS:

        def pick(name, model=m):
            return scores[f"{model}_{name}"]["policy"]

        commit = pick("commit")
        for selected, left, right in (
            (commit, direct, search),
            (pick("frozen"), commit, pick("frozen_first")),
            (pick("fresh"), commit, pick("fresh_first")),
            (pick("veto"), commit, pick("frozen")),
        ):
            report.require(
                all(a in (x, y) for a, x, y in zip(selected, left, right, strict=True)),
                key,
                "invalid switch",
            )
        report.require(
            pick("checked") in (commit, pick("fresh")), key, "partial fallback"
        )
    if task == "cliff":
        for arm in ARMS:
            report.require(
                scores[f"original_{arm}"]["policy"]
                == scores[f"pooled_{arm}"]["policy"],
                key,
                "deterministic replay disagreement",
            )


def encode(policy):
    return "a" + "".join("-" if x is None else str(x) for x in policy)


def examples(path):
    with (HERE / "examples.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    expected = {
        (task, int(case["data"]), int(case["model"]))
        for case in cases
        for task in report.TASKS
    }
    records = {}
    for key, raw in report.records(path):
        expected.remove(key)
        records[key] = raw
    report.require(not expected, path, "missing example trajectories")
    for case in cases:
        task = case["task"]
        key = (task, int(case["data"]), int(case["model"]))
        row = records[key]
        report.require(
            row["spec"] == dict(report.FIXED, seed=key[1], task=task)
            and row["arm"] == "double"
            and row["holdout_seed"] == int(case["holdout"]),
            key,
            "example settings changed",
        )
        points = row["checkpoints"]
        report.require(
            tuple(p["steps"] for p in points) == report.STEPS, key, "bad checkpoints"
        )
        block = points[report.STEPS.index(int(case["steps"]))][case["source"]]
        for label, arm in (
            ("commit", "commit"),
            ("expanded", case["variant"]),
            ("refreshed", "fresh"),
        ):
            report.require(
                encode(block[arm]["policy"]) == case[label + "_policy"]
                and abs(block[arm]["start"] - float(case[label + "_start"]))
                <= report.TOL,
                key,
                f"changed {label} policy or return",
            )
        report.require(
            abs(block["fresh"]["minimum"] - float(case["refreshed_minimum"]))
            <= report.TOL,
            key,
            "changed model prediction",
        )
        print(key, "verified", case["source"], case["steps"])


def from_run(path, grid, discovery):
    expected = {
        (t, d, m)
        for d, (models, _) in grid.items()
        for m in models
        for t in report.TASKS
    }
    prior = report.archived() if discovery else {}
    table = {}
    visits = []
    for key, row in sorted(report.records(path), key=lambda x: x[0]):
        report.require(key in expected, key, "duplicate or unexpected trajectory")
        expected.remove(key)
        task, d, m = key
        h = grid[d][1]
        report.require(
            row["arm"] == "double"
            and row["spec"] == dict(report.FIXED, task=task, seed=d)
            and row["holdout_seed"] == h,
            key,
            "protocol changed",
        )
        for step, point in zip(report.STEPS, row["checkpoints"], strict=True):
            idx = (*key, step)
            report.require(step == point["steps"], idx, "wrong checkpoint")
            direct, search = point["direct"], point["search"]
            case = {
                "task": task,
                "data": d,
                "model": m,
                "holdout": h,
                "steps": step,
                "direct": encode(direct),
                "search": encode(search),
            }
            losses = []
            for model in MODELS:
                block = point[model]
                report.require(set(block) == set(ARMS), idx, "wrong scope comparisons")
                for arm in ARMS:
                    label = f"{model}_{arm}"
                    score = block[arm]
                    minimum = score["minimum"]
                    report.require(
                        type(minimum) in (int, float) and math.isfinite(minimum),
                        idx,
                        "invalid model return",
                    )
                    if minimum < -report.TOL:
                        losses.append(label)
                    policy = score["policy"]
                    report.require(report.legal(task, policy), idx, "illegal arm")
                    token = (task, encode(policy), score["mean"], score["start"])
                    case[label] = table.setdefault(token, len(table))
                fallback = "commit" if block["fresh"]["minimum"] < 0 else "fresh"
                report.require(
                    block["checked"] == block[fallback]
                    and block["commit"]["minimum"] == 0
                    and block["checked"]["minimum"] >= 0,
                    idx,
                    "broken model check",
                )
            case["model_losses"] = " ".join(losses)
            if discovery:
                old = prior[idx]
                report.require(
                    old["direct"]["policy"] == direct
                    and old["search"]["policy"] == search
                    and old["single"]["policy"] == point["original"]["commit"]["policy"]
                    and report.same(old["single"], point["original"]["commit"]),
                    idx,
                    "prior fit changed",
                )
            visits.append(case)
    report.require(not expected, path, "incomplete trajectories")
    policies = [
        {"id": i, "task": t, "policy": p, "mean": mean, "start": start}
        for (t, p, mean, start), i in table.items()
    ]
    return visits, policies


def archived():
    tables = []
    for name, digest in ARCHIVE.items():
        path = HERE / name
        report.require(
            hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            path,
            "archive mismatch",
        )
        with path.open() as f:
            tables.append(list(csv.DictReader(f)))
    return tables


def decode(encoded):
    return [None if c == "-" else int(c) for c in encoded.removeprefix("a")]


def unpack(visits, policies, grid):
    table = {
        (r["task"], int(r["id"])): {
            "policy": decode(r["policy"]),
            "mean": float(r["mean"]),
            "start": float(r["start"]),
        }
        for r in policies
    }
    expected = {
        (t, d, m, h, step)
        for t in report.TASKS
        for d, (models, h) in grid.items()
        for m in models
        for step in report.STEPS
    }
    data = {}
    cache = {}
    for row in visits:
        t = row["task"]
        d, m, h, step = (int(row[k]) for k in ("data", "model", "holdout", "steps"))
        expected.remove((t, d, m, h, step))
        key = (t, d, m, step)
        point = {column: table[t, int(row[column])] for column in COLUMNS}
        check_policy(key, decode(row["direct"]), decode(row["search"]), point, cache)
        data[key] = point
    report.require(not expected, HERE, "incomplete panel")
    return data


def regressions(data, visits):
    for model in MODELS:
        for arm in ARMS[1:]:
            who = f"{model}_{arm}"
            base = f"{model}_commit"
            row = {
                "model": model,
                "arm": arm,
                "predicted_losses": sum(
                    who in v["model_losses"].split() for v in visits
                ),
            }
            for metric in report.OUTCOMES:
                diffs = [x[who][metric] - x[base][metric] for x in data.values()]
                row[metric + "_wins"] = sum(report.sign(d) > 0 for d in diffs)
                row[metric + "_losses"] = sum(report.sign(d) < 0 for d in diffs)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", help="raw JSON lines from the scope patch"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--discovery",
        action="store_true",
        help="check the previous seeds without a new test",
    )
    mode.add_argument(
        "--examples", action="store_true", help="verify four failure cases"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.examples:
        if not args.path or args.out:
            parser.error("example checks require input and do not export a panel")
        examples(args.path)
        return
    if args.discovery and args.path is None:
        parser.error("provide discovery JSON lines")
    grid = seeds(args.discovery)
    visits, policies = (
        from_run(args.path, grid, args.discovery) if args.path else archived()
    )
    data = unpack(visits, policies, grid)
    print(f"Checked {len(data)} matched cases and {len(policies)} policies")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        report.write(args.out, "panel", visits)
        report.write(args.out, "policies", policies)
        report.write(args.out, "regressions", regressions(data, visits))
        report.write(args.out, "summary", report.descriptive(data, grid, CONTRASTS))
    if not args.discovery:
        tests, votes = report.primary(data, grid, PRIMARY)
        for row in tests:
            print(
                row["arm"],
                row["outcome"],
                row["seed_wins"],
                row["seed_losses"],
                row["seed_ties"],
                row["holm_p"],
            )
        if args.out:
            report.write(args.out, "primary", tests)
            report.write(args.out, "votes", votes)


if __name__ == "__main__":
    main()
