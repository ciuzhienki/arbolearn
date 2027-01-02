"""Compare ordinary DQN with frozen bootstraps and fixed optimal labels."""

import argparse
import json
import lzma
import sys
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from training.quality import review as replay
from training.quality.review import PEERS, STEPS, require, sha, table
from training.quality.targets.collect import cases

ARCHIVE = HERE / "runs.jsonl.xz"
TARGETS = ("DQN", "Frozen", "Oracle")
MODELS = ("rust", *PEERS)


def prefix(row, original, key):
    n = original["spec"]["sync"]
    a, b = (r[key]["losses"][:n] for r in (row, original))
    return replay.first_step(a, b), replay.gap(a, b)


def paired_input(row, original, frozen):
    require(
        all(row[k] == original[k] for k in ("fixture", "prefix", "initial", "optimal"))
        and all(
            row["quality"][k] == original["quality"][k] for k in ("initial", "optimal")
        ),
        "different replay, initial predictions or optimal targets",
    )
    if frozen:
        for key in MODELS:
            weights = row[key]["weights"]
            _, gap = prefix(row, original, key)
            require(
                gap["outside"] == 0,
                f"{key} changed losses before first refresh",
            )
            require(
                weights["online"] == weights["target"],
                f"{key} did not refresh at the final update",
            )


def restore(data, primary, *, archived=True):
    meta, *rows = map(json.loads, data.splitlines())
    require(
        meta
        == json.loads(primary.splitlines()[0])
        | {"collect": sha((HERE / "collect.py").read_bytes())},
        "different controller, worker or GPU",
    )
    baseline = replay.restore(primary, archived=archived)
    short = replay.baseline()
    groups = {}
    lookup = {}
    seen = {}
    for task in replay.short.qa.TASKS:
        refs = baseline[task, "dqn"]
        groups[task, "DQN"] = refs
        for row in refs:
            lookup[task, row["spec"]["seed"]] = row
            for name, actions in row["actions"].items():
                score = row["quality"][name]
                seen[task, tuple(actions.items())] = score["start"], score["mean"]
        for name in TARGETS[1:]:
            groups[task, name] = []

    for row, spec in zip(rows, cases(), strict=True):
        key = spec["task"], spec["seed"]
        original = lookup[key]
        frozen = spec["method"] == "dqn"
        require(
            row["spec"] == spec | {"steps": STEPS},
            f"wrong task or intervention at {key}",
        )
        paired_input(row, original, frozen)
        replay.check_numerics(row)
        scores, actions, goals = replay.check_policies(
            row, short[key[0], "dqn", key[1]], seen
        )
        for peer in PEERS:
            require(row[peer]["jax"] == original[peer]["jax"], "different JAX version")
            replay.check_change(
                row[peer]["change"],
                actions[peer],
                actions["rust"],
                scores["rust"]["mean"] - scores[peer]["mean"],
            )
        name = "Frozen" if frozen else "Oracle"
        groups[key[0], name].append(
            row | {"quality": scores, "actions": actions, "goals": goals}
        )
    return groups


def failed(row, peer):
    return any(row[peer]["gap"][k]["outside"] for k in replay.FIELDS)


def switches(before, after, peer, test):
    pairs = [(test(a, peer), test(b, peer)) for a, b in zip(before, after, strict=True)]
    return f"{pairs.count((True, False))} / {pairs.count((False, True))}"


def changed_policy(row, peer):
    return row["actions"]["rust"] != row["actions"][peer]


def margins(row):
    """Action value lost at each state, relative to the best stored f32 label."""
    fixture = row["fixture"]
    for s, legal, q in zip(
        fixture["live"], fixture["legal"], row["optimal"], strict=True
    ):
        best = max(q)
        yield s, {k: best - q[legal.index(row["actions"][k][s])] for k in MODELS}


def tied_best(row, peer):
    return sum(
        row["actions"]["rust"][s] != row["actions"][peer][s]
        and gap["rust"] == gap[peer] == 0
        for s, gap in margins(row)
    )


def policy_delta(before, after):
    # One observation per shared seed. Keep the same direction as the quality review.
    pairs = []
    for a, b in zip(before, after, strict=True):
        require(a["spec"]["seed"] == b["spec"]["seed"], "different paired seed")
        pairs.append(
            {
                "spec": b["spec"],
                "quality": {
                    "rust": b["quality"]["rust"],
                    "reference": a["quality"]["rust"],
                },
            }
        )
    result = replay.paired(pairs, "reference")
    for k in replay.METRICS:
        yield replay.bounds(result[k])
    for k in ("start", "mean"):
        yield f"{result[k]['worse']} / {result[k]['better']}"


def tables(groups):
    scores, changes, gaps, flips, policies = [], [], [], [], []
    early, missed = [], []
    for (task, name), rows in groups.items():
        key = [task, name]
        ordinary = groups[task, "DQN"]
        results = [
            " / ".join(
                f"{fmean(r['quality'][m][k] for r in rows):.6g}" for k in replay.METRICS
            )
            for m in MODELS
        ]
        goals = (
            " / ".join(str(sum(r["goals"][m] for r in rows)) for m in MODELS)
            if task == "cliff"
            else "-"
        )
        scores.append([*key, *results, goals])
        if name != "DQN":
            changes.append([*key, *policy_delta(ordinary, rows)])
        if name == "Oracle":
            for r in rows:
                for s, regret in margins(r):
                    if any(regret.values()):
                        missed.append(
                            [
                                task,
                                r["spec"]["seed"],
                                s,
                                r["actions"]["optimal"][s],
                                *(r["actions"][m][s] for m in MODELS),
                                " / ".join(f"{regret[m]:.6g}" for m in MODELS),
                            ]
                        )
        if name == "Frozen":
            for a, b in zip(ordinary, rows, strict=True):
                for model in MODELS:
                    first, gap = prefix(b, a, model)
                    if first is not None:
                        early.append(
                            [
                                task,
                                a["spec"]["seed"],
                                replay.NAMES.get(model, "Rust"),
                                first,
                                f"{gap['max_abs']:.5g}",
                                gap["outside"],
                            ]
                        )
        for peer in PEERS:
            label = [*key, replay.NAMES[peer]]
            first = [replay.loss_steps(r, peer)[1] for r in rows]
            gaps.append(
                [
                    *label,
                    sum(failed(r, peer) for r in rows),
                    " ".join(str(i or "none") for i in first) if any(first) else "none",
                    *list(replay.drift(rows, peer))[1:],
                ]
            )
            if name != "DQN":
                flips.append(
                    [
                        *label,
                        switches(ordinary, rows, peer, failed),
                        switches(ordinary, rows, peer, changed_policy),
                    ]
                )
            for r in rows:
                if changed_policy(r, peer):
                    policies.append(
                        [
                            *label,
                            r["spec"]["seed"],
                            len(r[peer]["change"]["states"]),
                            tied_best(r, peer),
                            *(
                                f"{r['quality']['rust'][k] - r['quality'][peer][k]:+.6g}"
                                for k in replay.METRICS
                            ),
                        ]
                    )
    yield from table("Task,Targets,Rust,Native,Controls,Goals", scores)
    yield ""
    yield from table(
        "Task,Targets,Start,Mean,Q RMSE,Start Changes,Mean Changes", changes
    )
    yield ""
    yield from table(
        "Task,Targets,JAX,Failures,First Loss by Seed,Losses,Q,Online,Target,Actions",
        gaps,
    )
    yield ""
    yield from table("Task,Targets,JAX,Numerical,Policy", flips)
    if early:
        yield ""
        yield from table(
            "Task,Seed,Model,First Bit Change,Peak Loss Gap,Outside", early
        )
    if policies:
        yield ""
        yield from table(
            "Task,Targets,JAX,Seed,Actions,Tied Best,Start,Mean,Q RMSE", policies
        )
    if missed:
        yield ""
        yield from table(
            "Task,Seed,State,Best,Rust,Native,Controls,Target Gaps", missed
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="original target comparison JSONL")
    cli.add_argument("--primary", type=Path, help="original long comparison JSONL")
    cli.add_argument("--create", action="store_true", help="pack missing records")
    cli.add_argument(
        "--readme", action="store_true", help="also check tables with raw input"
    )
    cli.add_argument("--witness", nargs=3, metavar=("TASK", "TARGETS", "SEED"))
    args = cli.parse_args()
    if args.create and not args.raw:
        cli.error("--create needs --raw")
    primary = (
        args.primary.read_bytes()
        if args.primary
        else lzma.decompress(replay.ARCHIVE.read_bytes())
    )
    raw = args.raw.read_bytes() if args.raw else lzma.decompress(ARCHIVE.read_bytes())
    protocol = sha((HERE / "protocol.md").read_bytes())
    require(
        (HERE / "protocol.sha256").read_text().split() == [protocol, "protocol.md"],
        "changed protocol",
    )
    groups = restore(raw, primary, archived=not args.raw or args.create or args.readme)
    output = "\n".join(tables(groups))
    digests = [protocol, sha(primary), sha(raw)]
    if args.readme or not args.raw:
        doc = (HERE / "README.md").read_text()
        require(
            all(d in doc for d in digests)
            and all(t in doc for t in output.split("\n\n")),
            "different data or tables",
        )
    if args.raw and (args.create or args.readme) and ARCHIVE.exists():
        require(lzma.decompress(ARCHIVE.read_bytes()) == raw, "different raw data")
    elif args.create:
        with ARCHIVE.open("xb") as f:
            f.write(lzma.compress(raw, preset=3))
    if args.witness:
        print(json.dumps(replay.witness(groups, *args.witness), indent=2))
    else:
        print(*digests, sep="\n")
        print(output)
