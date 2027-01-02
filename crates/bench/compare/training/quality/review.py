"""Recheck the long GPU replay, its 64-step prefix, and paired policy changes."""

import argparse
import json
import lzma
import math
import re
import sys
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent.parent),
    str(HERE.parent),
    str(HERE.parent / "supervised"),
]

from control_metrics import ATOL, RTOL, policy_summary
from controls.guard.control import review as short
from controls.guard.control.qa_rolling import bits, finite, flat, panel, require
from controls.review import sha, table
from training.quality.cliff import cliff_rollout
from training.quality.run import PEERS, SEEDS, STEPS, gap

ARCHIVE = HERE / "runs.jsonl.xz"
SHORT_SHA = "9ec5e25255f09f63217a9ca1f7712f9d57d49c8bb31ebee4c1abd16bb6d6324a"
FIELDS = ("losses", "values", "online", "target")
METRICS = ("start", "mean", "q_rmse")
NAMES = {"short": "64 steps", "jax": "Native", "controls": "Controls"}
MODELS = ("initial", "short", "rust", *PEERS, "optimal")


def baseline(archive=None):
    data = lzma.decompress(short.ARCHIVE.read_bytes())
    require(sha(data) == SHORT_SHA, "changed short comparison")
    if archive:
        old = json.loads(data.splitlines()[0])
        require(
            archive["program"] == old["binaries"]["candidate"]
            and archive["gpu"] == old["gpu"],
            "changed archived candidate or GPU",
        )
    return {
        (*case, r["spec"]["seed"]): r["candidate"]
        for case, trials in short.restore(data).items()
        for r in trials
    }


def first_step(left, right):
    """Use one-based loss numbers, including the first pre-update observation."""
    if bits(left) == bits(right):
        return None
    return next(
        i
        for i, (x, y) in enumerate(zip(left, right, strict=True), 1)
        if bits([x]) != bits([y])
    )


def check_prefix(row, old, key):
    fixture = row["fixture"]
    for name, expected in old["fixture"].items():
        actual = row["prefix"] if name == "replay" else fixture[name]
        require(actual == expected, f"{key} changed {name} in the prefix")
    require(
        re.fullmatch("[0-9a-f]{64}", fixture["replay"])
        and fixture["replay"] != row["prefix"],
        f"{key} missing long replay digest",
    )
    before = old["fit"]["losses"]
    after = row["rust"]["losses"][: len(before)]
    require(len(after) == len(before), f"{key} missing prefix")
    first = first_step(after, before)
    if first:
        raise ValueError(
            f"{key} Rust loss {first} changed from {before[first - 1]} to {after[first - 1]}"
        )


def greedy(fixture, values):
    actions = {}
    for s, legal, qs in zip(fixture["live"], fixture["legal"], values, strict=True):
        finite(qs, len(legal))
        actions[s] = legal[qs.index(max(qs))]
    return actions


def cliff(actions):
    return cliff_rollout(actions)[:2]


def check_policies(row, old, seen):
    # The reverse triangle inequality bounds the effect of rounding the f64 oracle on RMSE.
    oracle = flat(row["optimal"])
    scores = row["quality"] | {"short": old["quality"]}
    bound = scores["optimal"]["q_rmse"]
    require(0 <= bound <= 1e-6 * max(1, *map(abs, oracle)), "invalid oracle error")
    actions = {}
    goals = {}
    task = row["spec"]["task"]
    for name in MODELS:
        score = scores[name]
        finite([score[k] for k in METRICS], 3)
        values = (
            row[name]
            if name in ("initial", "optimal")
            else (old["fit"] if name == "short" else row[name])["values"]
        )
        policy = actions[name] = greedy(row["fixture"], values)
        rmse = math.dist(flat(values), oracle) / math.sqrt(len(oracle))
        require(
            score["q_rmse"] >= 0 and abs(score["q_rmse"] - rmse) <= bound + 1e-9,
            "inconsistent Q error",
        )
        returns = (score["start"], score["mean"])
        require(
            seen.setdefault((task, tuple(policy.items())), returns) == returns,
            "identical actions, different scores",
        )
        if task == "cliff":
            goals[name], start = cliff(policy)
            mean = fmean(cliff_rollout(policy, s)[1] for s in policy)
            require(
                math.isclose(start, score["start"], abs_tol=1e-9)
                and math.isclose(mean, score["mean"], abs_tol=1e-9),
                "incorrect cliff return",
            )
    return scores, actions, goals


def check_change(change, before, after, delta):
    states = change["states"]
    require(
        [(s["state"], s["old"], s["new"]) for s in states]
        == [(i, a, after[i]) for i, a in before.items() if a != after[i]],
        "wrong greedy changes",
    )
    for s in states:
        finite([s["visits"], s["contribution"]], 2)
        require(0 < s["visits"] <= 20, "invalid discounted visits")
    total = math.fsum(s["contribution"] for s in states) + change["residual"]
    require(
        all(
            math.isclose(x, delta, abs_tol=1e-9) for x in (change["mean_delta"], total)
        ),
        "inconsistent policy contributions",
    )


def check_network(summary, size, same):
    n, i, peak = (summary[k] for k in ("outside", "first", "max_abs"))
    finite([peak], 1)
    require(
        summary["total"] == size
        and type(n) is int
        and 0 <= n <= size
        and peak >= 0
        and (not same or peak == 0)
        and (
            (n == 0 and i is None)
            or (n > 0 and peak > ATOL and type(i) is int and 0 <= i <= size - n)
        ),
        "inconsistent parameter summary",
    )


def check_numerics(row):
    rust = row["rust"]
    for name in ("rust", *PEERS):
        model = row[name]
        finite(model["losses"], row["spec"]["steps"])
        require(min(model["losses"]) >= 0, "negative loss")
        for k in ("online", "target"):
            require(
                re.fullmatch("[0-9a-f]{64}", model["weights"][k]),
                "invalid network digest",
            )
    for peer in PEERS:
        model = row[peer]
        for k, fn in (("losses", list), ("values", flat)):
            require(
                model["gap"][k] == gap(fn(rust[k]), fn(model[k])),
                f"incorrect {k} summary",
            )
        for k in ("online", "target"):
            check_network(
                model["gap"][k],
                row["fixture"]["size"],
                rust["weights"][k] == model["weights"][k],
            )


def restore(data, *, archived=True):
    meta, *rows = map(json.loads, data.splitlines())
    require(
        meta["steps"] == STEPS == 1024
        and meta["seeds"] == SEEDS == 6
        and (meta["atol"], meta["rtol"]) == (ATOL, RTOL)
        and meta["gpu"].startswith("NVIDIA A16,")
        and meta["inputs"]["run.py"] == sha((HERE / "run.py").read_bytes())
        and meta["inputs"]["qa_rolling.py"] == short.CONTROLLER,
        "unexpected protocol or workers",
    )
    previous = baseline(meta if archived else None)
    groups = {case: [] for case in short.qa.CASES}
    observed, seen = {}, {}
    versions = set()
    for row, (spec, _) in zip(rows, panel(SEEDS), strict=True):
        key = spec["task"], spec["method"], spec["seed"]
        require(row["spec"] == spec | {"steps": STEPS}, f"expected {key}")
        old = previous[key]
        check_prefix(row, old, key)
        shared = row["fixture"], row["initial"], row["optimal"]
        require(
            observed.setdefault((key[0], key[2]), shared) == shared,
            "different fixture across estimators",
        )
        scores, actions, goals = check_policies(row, old, seen)
        check_numerics(row)
        for peer in PEERS:
            versions.add(row[peer]["jax"])
            check_change(
                row[peer]["change"],
                actions[peer],
                actions["rust"],
                scores["rust"]["mean"] - scores[peer]["mean"],
            )
        groups[key[:2]].append(
            row | {"quality": scores, "actions": actions, "goals": goals}
        )
    require(
        len(versions) == 1 and (not archived or versions == {"0.12.2"}),
        "unexpected JAX versions",
    )
    return groups


def paired(rows, peer):
    trials = [
        {
            "spec": r["spec"],
            "train": {k: {"quality": r["quality"][k]} for k in ("rust", peer)},
        }
        for r in rows
    ]
    (result,) = policy_summary(trials, peer).values()
    return result["paired"] | {"q_rmse": result["q_rmse"]}


def bounds(stats):
    low, high = stats["median_interval"]
    return f"{stats['median_delta']:.4g} [{low:.4g}, {high:.4g}]"


def loss_steps(row, peer):
    exact = first_step(row["rust"]["losses"], row[peer]["losses"])
    index = row[peer]["gap"]["losses"]["first"]
    return exact, None if index is None else index + 1


def shared_losses(rows):
    # The Rust prefix already passed the bit comparison with the short candidate.
    n = short.qa.BASE["steps"]
    rust = flat(r["rust"]["losses"][:n] for r in rows)
    for name in ("rust", *PEERS):
        peer = flat(r[name]["losses"][:n] for r in rows)
        changed = sum(bits([x]) != bits([y]) for x, y in zip(rust, peer, strict=True))
        g = gap(rust, peer)
        yield [
            NAMES.get(name, "Rust"),
            len(rust),
            changed,
            g["outside"],
            f"{g['max_abs']:.5g}",
        ]


def witness(groups, task, method, seed):
    row = next(
        (r for r in groups[task, method] if r["spec"]["seed"] == int(seed)), None
    )
    require(row is not None, "unknown seed")
    result = {"spec": row["spec"], "quality": row["quality"]}
    if task == "cliff":
        result["paths"] = {k: cliff_rollout(v)[2] for k, v in row["actions"].items()}
    for peer in PEERS:
        model = row[peer]
        report = {"gap": model["gap"], "changes": []}
        for label, step in zip(
            ("first_loss_difference", "first_loss_failure"),
            loss_steps(row, peer),
            strict=True,
        ):
            if step:
                report[label] = {
                    "step": step,
                    "rust": row["rust"]["losses"][step - 1],
                    peer: model["losses"][step - 1],
                }
        for s in model["change"]["states"]:
            i = row["fixture"]["live"].index(s["state"])
            legal = row["fixture"]["legal"][i]
            a, b = legal.index(s["old"]), legal.index(s["new"])
            x, y = model["values"][i], row["rust"]["values"][i]
            report["changes"].append(
                s | {"old_margin": x[a] - x[b], "new_margin": y[b] - y[a]}
            )
        result[peer] = report
    return result


def drift(rows, peer):
    def earliest(steps):
        return min((s for s in steps if s is not None), default="none")

    steps = zip(*(loss_steps(r, peer) for r in rows), strict=True)
    yield " / ".join(map(str, map(earliest, steps)))
    for k in FIELDS:
        gaps = [r[peer]["gap"][k] for r in rows]
        yield f"{sum(g['outside'] for g in gaps)} / {max(g['max_abs'] for g in gaps):.3g}"
    actions = [len(r[peer]["change"]["states"]) for r in rows]
    yield f"{sum(actions)} / {sum(map(bool, actions))}"


def switches(rows):
    def different(r, peer, k):
        if k == "any":
            return any(different(r, peer, kind) for kind in FIELDS)
        if k == "policy":
            return r["actions"][peer] != r["actions"]["rust"]
        if k in ("mean", "start"):
            return r["quality"][peer][k] != r["quality"]["rust"][k]
        return r[peer]["gap"][k]["outside"] > 0

    for k, name in zip(
        (*FIELDS, "any", "policy", "start", "mean"),
        (
            "Losses",
            "Q",
            "Online",
            "Target",
            "Any numerical failure",
            "Policy",
            "Start",
            "Mean",
        ),
        strict=True,
    ):
        pairs = [tuple(different(r, p, k) for p in PEERS) for r in rows]
        yield [
            name,
            pairs.count((True, False)),
            pairs.count((False, True)),
            pairs.count((True, True)),
            pairs.count((False, False)),
        ]


def adverse(rows):
    for peer, name in NAMES.items():
        for k in ("start", "mean"):

            def delta(r, metric=k, side=peer):
                return r["quality"]["rust"][metric] - r["quality"][side][metric]

            worst = min(rows, key=delta)
            if delta(worst) < 0:
                spec = worst["spec"]
                yield [
                    name,
                    k,
                    spec["task"],
                    "DQN" if spec["method"] == "dqn" else "Double DQN",
                    spec["seed"],
                    f"{delta(worst):.7g}",
                ]


def tables(groups):
    scores, changes, gaps, goals = [], [], [], []
    for case, rows in short.labelled(groups):
        means = [
            " / ".join(
                f"{fmean(r['quality'][name][k] for r in rows):.6g}" for k in METRICS
            )
            for name in MODELS
        ]
        scores.append([*case, *means])
        if case[0] == "cliff":
            goals.append([*case, *(sum(r["goals"][k] for r in rows) for k in MODELS)])
        for peer, label in NAMES.items():
            stats = paired(rows, peer)
            changes.append(
                [
                    *case,
                    label,
                    *(bounds(stats[k]) for k in METRICS),
                    f"{stats['mean']['worse']} / {stats['mean']['better']}",
                ]
            )
        for peer in PEERS:
            gaps.append([*case, NAMES[peer], *drift(rows, peer)])

    rows = flat(groups.values())
    header = "Task,Method,Initial,64 Steps,Rust,Native,Controls,Optimal"
    yield from table(header, scores)
    yield ""
    yield from table(header, goals)
    yield ""
    yield from table("Task,Method,Against,Start,Mean,Q RMSE,Worse / Better", changes)
    yield ""
    yield from table(
        "Model,Losses at 1 to 64,Bit Differences,Outside,Maximum", shared_losses(rows)
    )
    yield ""
    yield from table("Task,Method,JAX,First Loss,Losses,Q,Online,Target,Actions", gaps)
    yield ""
    yield from table("Measure,Native Only,Controls Only,Both,Neither", switches(rows))
    worst = [
        w
        for task in short.qa.TASKS
        for w in adverse([r for r in rows if r["spec"]["task"] == task])
    ]
    if worst:
        yield ""
        yield from table("Against,Measure,Task,Method,Seed,Change", worst)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="read the original JSONL")
    cli.add_argument(
        "--witness",
        nargs=3,
        metavar=("TASK", "METHOD", "SEED"),
        help="show loss witnesses and policy changes",
    )
    cli.add_argument("--create", action="store_true", help="write the missing archive")
    cli.add_argument(
        "--readme", action="store_true", help="check tables with raw input"
    )
    args = cli.parse_args()
    if args.create and not args.raw:
        cli.error("--create needs --raw")
    data = args.raw.read_bytes() if args.raw else lzma.decompress(ARCHIVE.read_bytes())
    groups = restore(data, archived=not args.raw or args.create or args.readme)
    output = "\n".join(tables(groups))
    if not args.raw or args.readme:
        doc = (HERE / "README.md").read_text()
        require(
            sha(data) in doc and all(t in doc for t in output.split("\n\n")),
            "different data or tables",
        )
    if args.raw and (args.create or args.readme) and ARCHIVE.exists():
        require(lzma.decompress(ARCHIVE.read_bytes()) == data, "different raw results")
    elif args.create:
        packed = lzma.compress(data, preset=3)
        require(len(packed) <= 3 * 2**19, f"archive size {len(packed)} bytes")
        with ARCHIVE.open("xb") as stream:
            stream.write(packed)
    if args.witness:
        print(json.dumps(witness(groups, *args.witness), indent=2))
    else:
        print(sha(data))
        print(output)


if __name__ == "__main__":
    main()
