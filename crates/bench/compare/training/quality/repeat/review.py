"""Check independent CliffWalking repeats before interpreting shorter fits."""

import argparse
import json
import lzma
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from training.quality import review as replay
from training.quality.repeat.collect import LENGTHS
from training.quality.repeat.routes import diagnose, estimates
from training.quality.review import PEERS, STEPS, first_step, flat, require, sha, table

ARCHIVE = HERE / "runs.jsonl.xz"
EARLY = LENGTHS[1:]
ORDER = (*EARLY, STEPS)
WORKERS = ("rust", *PEERS)
METHODS = {"dqn": "DQN", "double": "Double DQN"}


def check_input(row, original, n):
    require(row["spec"] == original["spec"] | {"steps": n}, "wrong trial or length")
    ref = original["fixture"]
    digest = row["fixture"]["replay"]
    require(
        re.fullmatch("[a-f0-9]{64}", digest)
        and (digest == ref["replay"]) == (n == STEPS)
        and digest != row["prefix"]
        and row["fixture"] == ref | {"replay": digest}
        and all(row[k] == original[k] for k in ("prefix", "optimal")),
        "different initial weights, actions, targets or replay",
    )
    require(all(row[p]["jax"] == original[p]["jax"] for p in PEERS), "changed JAX")


def restore(data, primary, *, archived=True):
    meta, *rows = map(json.loads, data.splitlines())
    require(
        LENGTHS == (1024, 896, 960)
        and meta
        == json.loads(primary.splitlines()[0])
        | {
            "collect": sha((HERE / "collect.py").read_bytes()),
            "lengths": list(LENGTHS),
        },
        "different collector, worker, device or protocol",
    )
    baseline = replay.restore(primary, archived=archived)
    short = replay.baseline()
    cases = {
        (method, r["spec"]["seed"]): {"original": r}
        for method in METHODS
        for r in baseline["cliff", method]
    }
    seen, inputs = {}, {}
    keys = [
        (s["method"], s["seed"])
        for s, _ in replay.panel(replay.SEEDS)
        if s["task"] == "cliff"
    ]
    schedule = ((n, key) for n in LENGTHS for key in keys)
    for row, (n, key) in zip(rows, schedule, strict=True):
        check_input(row, cases[key]["original"], n)
        digest = row["fixture"]["replay"]
        require(
            inputs.setdefault((n, key[1]), digest) == digest,
            "different replay across estimators",
        )
        replay.check_numerics(row)
        scores, actions, goals = replay.check_policies(row, short["cliff", *key], seen)
        for p in PEERS:
            replay.check_change(
                row[p]["change"],
                actions[p],
                actions["rust"],
                scores["rust"]["mean"] - scores[p]["mean"],
            )
        cases[key][n] = row | {"actions": actions, "goals": goals}
    require(
        len(set(inputs.values())) == len(inputs),
        "reused replay across lengths or seeds",
    )
    return cases


def loss_gap(shorter, longer):
    prefix = longer[: len(shorter)]
    gap = replay.gap(shorter, prefix)
    i = gap.pop("first")
    return {
        "first_step": first_step(shorter, prefix),
        "first_outside": None if i is None else i + 1,
        **gap,
    }


def repeat(case, worker):
    old, new = case["original"], case[STEPS]
    a, b = old[worker], new[worker]
    return {
        "loss": loss_gap(b["losses"], a["losses"]),
        "q": first_step(flat(b["values"]), flat(a["values"])),
        "online": a["weights"]["online"] != b["weights"]["online"],
        "target": a["weights"]["target"] != b["weights"]["target"],
        "actions": old["actions"][worker] != new["actions"][worker],
        "goal": old["goals"][worker] != new["goals"][worker],
    }


def prefixes(case, worker, n):
    losses = case[n][worker]["losses"]
    return [
        loss_gap(losses, case[key][worker]["losses"]) for key in ("original", STEPS)
    ]


def path(row, worker):
    goal, score, states = replay.cliff_rollout(row["actions"][worker])
    # Without a fall, 256 costs of one sum to just above -20. Any fall occurs before the first state repeats.
    outcome = str(len(states) - 1) if goal else "fall" if score < -20 else "loop"
    return outcome, states


def witness(case):
    return {
        w: {
            "repeat": repeat(case, w),
            "decisions": {k: diagnose(row, w) for k, row in case.items()},
            "prefixes": {n: prefixes(case, w, n) for n in EARLY},
            "paths": {k: path(row, w) for k, row in case.items()},
            "changed_states": [
                s
                for s in case[STEPS]["actions"][w]
                if len({case[n]["actions"][w][s] for n in ORDER}) > 1
            ],
        }
        for w in WORKERS
    }


def changed(case, worker, read):
    # One vote even when a policy changes at both comparisons.
    first, *later = (read(case[n], worker) for n in ORDER)
    return any(first != value for value in later)


def outcomes(rows, worker):
    yield from (sum(c[n]["goals"][worker] for c in rows) for n in ORDER)
    for read in (
        lambda r, w: r["goals"][w],
        path,
        lambda r, w: r["actions"][w][36],
        lambda r, w: r["actions"][w],
    ):
        yield sum(changed(c, worker, read) for c in rows)


def label(worker):
    return replay.NAMES.get(worker, "Rust")


def sensitivity(cases):
    for worker in WORKERS:
        for field, title, read in (("losses", "Losses", list), ("values", "Q", flat)):
            gaps = [
                loss_gap(
                    read(case[STEPS][worker][field]),
                    read(case["original"][worker][field]),
                )
                for case in cases
            ]
            yield [
                label(worker),
                title,
                *(
                    min((g[k] for g in gaps if g[k]), default="none")
                    for k in ("first_step", "first_outside")
                ),
                sum(g["outside"] for g in gaps),
                sum(g["total"] for g in gaps),
                f"{max(g['max_abs'] for g in gaps):.5g}",
            ]


def prefix_table(cases):
    for worker in WORKERS:
        for n in EARLY:
            for ref, gaps in zip(
                ("Original", "Repeat"),
                zip(*(prefixes(c, worker, n) for c in cases), strict=True),
                strict=True,
            ):
                steps = [g["first_step"] for g in gaps if g["first_step"]]
                yield [
                    label(worker),
                    n,
                    ref,
                    len(steps),
                    min(steps, default="none"),
                    sum(g["outside"] for g in gaps),
                    f"{max(g['max_abs'] for g in gaps):.5g}",
                ]


def verification_rows(cases, primary):
    """Give the Rust checker every legal score and the observed direct returns."""
    # restore() already verified the complete primary panel. Only CliffWalking
    # has separate repetitions and an independent Python model for each depth.
    for line in primary.splitlines()[1:]:
        row = json.loads(line)
        if row["spec"]["task"] != "cliff":
            yield from export_fit(row, "original")
    for case in cases.values():
        for n in ("original", *ORDER):
            yield from export_fit(case[n], n)


def export_fit(row, fit):
    fixture = row["fixture"]
    task = row["spec"]["task"]
    require(row["spec"]["gamma"] == 0.95, "unexpected evaluation discount")
    for worker in WORKERS:
        scores = row["quality"][worker]
        yield (
            task,
            worker,
            fit,
            row["spec"]["method"],
            row["spec"]["seed"],
            scores["start"],
            scores["mean"],
        )
        levels = list(estimates(row, worker)) if task == "cliff" else []
        for s, legal, q in zip(
            fixture["live"], fixture["legal"], row[worker]["values"], strict=True
        ):
            masks = []
            for level in levels:
                best = max(level[s].values())
                masks.append(sum(1 << a for a, x in level[s].items() if x == best))
            yield (s, *legal, *q, *masks)


def decision_tables(cases):
    margins, plans = [], []
    for n in ("original", *ORDER):
        run = {"original": "First 1024", STEPS: "Repeat 1024"}.get(n, n)
        for w in WORKERS:
            rows = [diagnose(c[n], w) for c in cases.values()]
            failed = [d for d in rows if d["changes"]]
            factors = [d["factor"] for d in failed]
            margins.append(
                [
                    run,
                    label(w),
                    len(failed),
                    sum(d["changes"] == 1 for d in failed),
                    max((d["changes"] for d in failed), default=0),
                    f"{min(factors):.2f}" if failed else "none",
                    f"{median(factors):.2f}" if failed else "none",
                ]
            )
            lost = [d for d in rows if d["fixed"][2].goal and not d["fixed"][4].goal]
            plans.append(
                [
                    run,
                    label(w),
                    *(
                        sum(d[key][depth].goal for d in rows)
                        for key, depth in (
                            ("fixed", 0),
                            ("fixed", 1),
                            ("fixed", 2),
                            ("blocks", 2),
                            ("fixed", 4),
                            ("blocks", 4),
                        )
                    ),
                    len(lost),
                    sum(d["tied_route"] for d in lost),
                    sum(d["blocks"][4].goal for d in lost),
                    sum(d["fixed"][4].goal and not d["blocks"][4].goal for d in rows),
                ]
            )
    yield from table(
        "Fit,Worker,Failures,One Edit,Max Edits,Min Factor,Median Factor", margins
    )
    yield ""
    yield from table(
        "Fit,Worker,Direct,D1,D2,B2,D4,B4,Lost,Ties,Recovered,Regressed", plans
    )


def tables(cases):
    repeated, goals, lengths = [], [], []
    for method, name in METHODS.items():
        rows = {s: c for (m, s), c in cases.items() if m == method}
        for w in WORKERS:
            pairs = [repeat(c, w) for c in rows.values()]
            repeated.append(
                [
                    name,
                    label(w),
                    sum(x["loss"]["first_step"] is not None for x in pairs),
                    *(
                        sum(bool(x[k]) for x in pairs)
                        for k in ("q", "online", "target", "actions", "goal")
                    ),
                ]
            )
            goals.append([name, label(w), *outcomes(rows.values(), w)])
        for seed, case in rows.items():
            lengths.append(
                [
                    name,
                    seed,
                    *(" / ".join(path(case[n], w)[0] for n in ORDER) for w in WORKERS),
                ]
            )
    yield from table("Method,Worker,Losses,Q,Online,Target,Policy,Goal", repeated)
    yield ""
    yield from table(
        "Worker,Measure,First Bit,First Outside,Outside,Total,Maximum",
        sensitivity(cases.values()),
    )
    yield ""
    yield from table(
        "Worker,Length,Against,Changed,First,Outside,Maximum",
        prefix_table(cases.values()),
    )
    yield ""
    yield from table("Method,Worker,896,960,1024,Goal,Path,First Action,Policy", goals)
    yield ""
    yield from table("Method,Seed,Rust,Native,Controls", lengths)
    yield ""
    yield from decision_tables(cases)


def render_readme(doc, output):
    """Fill the table positions in narrative order, preserving the prose."""
    # Capture each run of pipe-prefixed lines, leaving all blank lines in place.
    blocks = re.split(r"(^\|.*(?:\n\|.*)*)", doc, flags=re.MULTILINE)
    generated = output.split("\n\n")
    require(len(blocks[1::2]) == len(generated), "missing or extra README table")
    blocks[1::2] = generated
    return "".join(blocks)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="read the repeat JSONL")
    cli.add_argument("--primary", type=Path, help="use the original long replay JSONL")
    cli.add_argument("--witness", nargs=2, metavar=("METHOD", "SEED"))
    cli.add_argument(
        "--decisions", action="store_true", help="export rows for the Rust check"
    )
    cli.add_argument("--create", action="store_true", help="write the missing archive")
    cli.add_argument(
        "--readme", action="store_true", help="also check tables for raw input"
    )
    cli.add_argument(
        "--render", action="store_true", help="print the README with regenerated tables"
    )
    args = cli.parse_args()
    if args.decisions and (args.raw or args.primary or args.witness or args.render):
        cli.error("--decisions uses all published rows")
    if args.create and not args.raw:
        cli.error("--create needs --raw")
    if args.render and (args.raw or args.primary or args.witness):
        cli.error("--render uses the published archives without a witness")
    raw = args.raw.read_bytes() if args.raw else lzma.decompress(ARCHIVE.read_bytes())
    primary = (
        args.primary.read_bytes()
        if args.primary
        else lzma.decompress(replay.ARCHIVE.read_bytes())
    )
    protocol = sha((HERE / "protocol.md").read_bytes())
    require(
        (HERE / "protocol.sha256").read_text().split() == [protocol, "protocol.md"],
        "changed protocol",
    )
    cases = restore(raw, primary, archived=not args.raw or args.create or args.readme)
    output = "\n".join(tables(cases))
    digests = [protocol, sha(primary), sha(raw)]
    if not args.raw or args.readme:
        doc = (HERE / "README.md").read_text()
        require(all(s in doc for s in digests), "different input")
        rendered = render_readme(doc, output)
        if args.render:
            print(rendered, end="")
            return
        require(doc == rendered, "different README tables or order")
    if args.raw and (args.readme or args.create) and ARCHIVE.exists():
        require(raw == lzma.decompress(ARCHIVE.read_bytes()), "different raw results")
    elif args.create:
        packed = lzma.compress(raw, preset=3)
        require(len(packed) <= 3 * 2**19, f"archive size {len(packed)} bytes")
        with ARCHIVE.open("xb") as stream:
            stream.write(packed)
    if args.decisions:
        for record in verification_rows(cases, primary):
            print(*record)
    elif args.witness:
        method, seed = args.witness
        print(json.dumps(witness(cases[method, int(seed)]), indent=2))
    else:
        print(*digests, output, sep="\n")


if __name__ == "__main__":
    main()
