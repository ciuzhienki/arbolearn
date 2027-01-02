"""Recompute the readout diagnostics from the small archive or from Rust logs."""
# usage: review.py ROOT FOLDER [--fit TASK SEED] [--save LOGS | --replay LOGS]

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from truth import interventions, reset_return

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cross"))
import audit as cross
from audit import TASKS, TOL, N, mean_se, records, require, valid_policy

FRESH = {31845000: "fresh_a", 31846000: "fresh_b"}
CLIFF = (31835145, 31843253, 31844052, 31844001)
REF = {"AQ": "AA", "AP": "PA", "MQ": "MM", "MP": "PM"}
EXTRA = ("AV", "AR", "MV", "MR")
ARMS = (*REF, *EXTRA)
WORK = ("a_rows", "m_rows")
META = ("trust", "draws", "roots")
READ = ("AQ", "AV", "AR", "AP", "MQ", "MV", "MR", "MP")


def load(path, starts):
    fits, choices = {}, {}
    index = 0
    trace_header = False
    header = ("task", "seed", *META, *WORK, *READ, *("p" + a for a in READ))
    trace = (
        "seed",
        "rule",
        "state",
        "action",
        "visits",
        "value",
        "prior",
        "scale",
        *"QVRP",
    )
    with path.open() as f:
        for line in f:
            if not line.startswith(("read,", "choice,")):
                continue
            kind, *parts = line.strip().split(",")
            if kind == "read":
                if parts[0] == "task":
                    require(
                        tuple(parts) == header
                        and index < len(starts)
                        and len(fits) == index * N * len(TASKS),
                        "wrong panel header",
                    )
                    first = starts[index]
                    index += 1
                    trace_header = False
                    continue
                r = dict(zip(header, parts, strict=True))
                key = r["task"], int(r["seed"])
                require(
                    trace_header
                    and key[0] in TASKS
                    and key not in fits
                    and first <= key[1] < first + N,
                    "invalid fit",
                )
                fits[key] = r
            elif parts[0] == "seed":
                require(
                    index and not trace_header and tuple(parts) == trace,
                    "wrong trace header",
                )
                trace_header = True
            else:
                seed, rule, state, action, count, value, prior, scale, *moves = parts
                key = int(seed), rule, int(state)
                require(
                    trace_header
                    and first <= key[0] < first + N
                    and key[0] in CLIFF
                    and rule in ("A", "M")
                    and 0 <= key[2] < 37,
                    "unexpected diagnostic root",
                )
                info = dict(
                    zip(
                        ("seed", "rule", "state", "scale", *"QVRP"),
                        (seed, rule, state, scale, *moves),
                        strict=True,
                    )
                )
                row = choices.setdefault(key, info.copy())
                require(
                    info.items() <= row.items()
                    and action in ("0", "1", "2", "3")
                    and "n" + action not in row,
                    "conflicting action trace",
                )
                for name, x in zip("nqp", (count, value, prior), strict=True):
                    row[name + action] = x
    require(
        index == len(starts) and len(fits) == index * N * len(TASKS),
        "missing fit or panel",
    )
    return fits, choices


def prior(meta, task, seed, row):
    require(int(row["seed"]) == seed, "misaligned crossover")
    x = cross.decode(task, seed, meta | row, compact=True)
    result = {k: x[k] for k in WORK}
    for arm, key in REF.items():
        result[arm], result["p" + arm] = x[key], x["p" + key]
    return result


def unpack(task, seed, meta, ref, raw, saved):
    """Reuse previous controls and reference identical policies only within a fit."""
    row = {"seed": seed, **ref}
    out = {"seed": seed}
    fields = raw if raw else saved
    require(int(fields["seed"]) == seed, "wrong fit")
    if raw:
        require(all(float(raw[k]) == float(meta[k]) for k in META), "changed exposure")
    for tree, k in zip("am", WORK, strict=True):
        n = row[k] if ref and not raw else int(fields[k])
        require(
            int(meta["visited_" + tree]) <= n <= 128 * int(meta["roots"]),
            "invalid work",
        )
        if ref:
            require(n == ref[k], "work differs from crossover")
        else:
            out[k] = n
        row[k] = n
    seen, scores = {}, {}
    for arm in ARMS:
        key = "p" + arm
        if raw:
            score, policy = float(raw[arm]), raw[key]
        elif arm in ref:
            score, policy = ref[arm], ref[key]
        else:
            item = saved[arm]
            if item in ARMS:
                require(item in row, "forward policy reference")
                score, policy = row[item], row["p" + item]
            else:
                value, policy = item.split(":")
                score = float(value)
        require(math.isfinite(score) and valid_policy(task, policy), "illegal policy")
        require(
            scores.setdefault(policy, score) == score, "same policy, conflicting value"
        )
        require(
            abs(reset_return(task, seed, policy) - score) <= TOL,
            f"{task} {seed} {arm} disagrees with the reset return",
        )
        if arm in ref:
            require((score, policy) == (ref[arm], ref[key]), "crossover mismatch")
        else:
            out[arm] = seen.get(policy, f"{score}:{policy}")
        row[arm], row[key] = score, policy
        seen.setdefault(policy, arm)
    return row, out


def verify_trace(entry, fit):
    required = {"seed", "rule", "state", "scale", *"QVRP"}
    required.update(k + str(i) for i in range(4) for k in "nqp")
    require(entry.keys() == required, "incomplete action trace")
    seed, rule, state = int(entry["seed"]), entry["rule"], int(entry["state"])
    scale = float(entry["scale"])
    require(math.isfinite(scale) and scale >= 0, "invalid scale")
    row = {"seed": seed, "rule": rule, "state": state, "scale": scale}
    for k in "QVRP":
        row[k] = int(entry[k])
        require(row[k] == int(fit["p" + rule + k][state]), "wrong selected action")
    for i in range(4):
        for c in "nqp":
            k = c + str(i)
            row[k] = (int if c == "n" else float)(entry[k])
            require(math.isfinite(row[k]) and (c == "q" or row[k] > 0), "bad trace")
    visits, q, p = ([row[c + str(i)] for i in range(4)] for c in "nqp")
    # Allow rounding of the normalized f32 priors in their total only. Score the stored values directly.
    require(sorted(visits) == [16, 16, 48, 48], "invalid halving counts")
    require(abs(math.fsum(p) - 1) <= 2**-24, "invalid prior mass")
    logits = [scale * v + math.log(w) for v, w in zip(q, p, strict=True)]
    require(all(map(math.isfinite, logits)), "nonfinite logit")
    for greedy, score in (("Q", "R"), ("V", "P")):
        ids = [i for i in range(4) if greedy == "Q" or visits[i] == max(visits)]
        best = max(q[i] for i in ids)
        require(
            row[greedy] == min(i for i in ids if best - q[i] <= TOL),
            "wrong greedy move",
        )
        action = row[score]
        require(
            action in ids
            and max(logits[i] for i in ids) - logits[action]
            <= TOL * (1 + abs(logits[action])),
            "wrong score winner",
        )
    return row


def verify_roots(seed, traces, fit):
    for state in range(37):
        require(all((seed, rule, state) in traces for rule in "AM"), "missing root")
        a, m = (verify_trace(traces.pop((seed, rule, state)), fit) for rule in "AM")
        require(all(a[f"p{i}"] == m[f"p{i}"] for i in range(4)), "changed prior")
        yield a
        yield m


def decompose(x):
    result = {}
    for tree in "AM":
        q, v, r, p = (x[tree + a] for a in "QVRP")
        visits, score = ((v - q) + (p - r)) / 2, ((r - q) + (p - v)) / 2
        require(abs(visits + score - (p - q)) <= TOL, "wrong decomposition")
        result.update(
            {tree + "_visits": visits, tree + "_score": score, tree + "_play": p - q}
        )
    for key in ("visits", "score", "play"):
        result["gap_" + key] = result["M_" + key] - result["A_" + key]
    return result


def summarize(key, values, out):
    mean, se = mean_se(values)
    absolute, abs_se = mean_se(list(map(abs, values)))
    downside, down_se = mean_se([max(0.0, -v) for v in values])
    stats = {
        "mean": mean,
        "se": se,
        "abs": absolute,
        "abs_se": abs_se,
        "downside": downside,
        "down_se": down_se,
        "wins": sum(x > TOL for x in values),
        "losses": sum(x < -TOL for x in values),
        "min": min(values),
        "seed": key["first"] + values.index(min(values)),
    }
    out.append(key | stats)
    return stats


def screen(delta, risk, base):
    return {
        "mean_ok": delta["mean"] >= -2 * delta["se"],
        "count_ok": risk["losses"] <= base["losses"],
        "downside_ok": risk["downside"] <= base["downside"],
    }


def panel(task, first, rows, output):
    key = {"task": task, "first": first}
    parts = [decompose(r) for r in rows]
    for name in parts[0]:
        summarize(key | {"term": name}, [r[name] for r in parts], output["effects"])
    risks = {}
    for arm in ARMS:
        mean, se = mean_se([r[arm] for r in rows])
        risks[arm] = summarize(
            key | {"arm": arm, "return": mean, "return_se": se},
            [r[arm] - r["AP"] for r in rows],
            output["policies"],
        )
    original = {r["seed"] for r in rows if r["MP"] - r["AP"] < -TOL}
    for arm in ("AQ", "AV", "AR", "MQ", "MV", "MR"):
        delta = summarize(
            key | {"arm": arm},
            [r[arm] - r[arm[0] + "P"] for r in rows],
            output["remove"],
        )
        if arm[0] == "M":
            changed = {r["seed"] for r in rows if r[arm] - r["AP"] < -TOL}
            saved, new = original - changed, changed - original
            output["switches"].append(
                key
                | {
                    "arm": arm,
                    "avoided": " ".join(map(str, sorted(saved))),
                    "new": " ".join(map(str, sorted(new))),
                }
            )
            if first not in FRESH:
                continue
            tests = screen(delta, risks[arm], risks["MP"])
            output["screen"].append(
                key
                | {
                    "arm": arm,
                    "mean": delta["mean"],
                    "se": delta["se"],
                    "losses": risks[arm]["losses"],
                    "mp_losses": risks["MP"]["losses"],
                    "downside": risks[arm]["downside"],
                    "mp_downside": risks["MP"]["downside"],
                    **tests,
                    "pass": all(tests.values()),
                    "avoided": len(saved),
                    "new": len(new),
                }
            )


def check_previous(source, effects):
    previous = {
        (r["task"], int(r["first"])): r
        for r in records(source / "effects.csv")
        if r["effect"] == "play"
    }
    for row in effects:
        if row["term"] == "gap_play" and row["first"] in cross.ALL:
            old = previous.pop((row["task"], row["first"]))
            for k, field in (
                ("mean", "mean"),
                ("se", "se"),
                ("wins", "gains"),
                ("losses", "losses"),
                ("min", "min"),
                ("seed", "min_seed"),
            ):
                require(row[k] == float(old[field]), "wrong crossover play effect")
    require(not previous, "unexpected crossover panel")


def review(root, folder, logs, save, fit):
    source = root / "cross"
    meta = {(r["task"], int(r["first"])): r for r in records(source / "panels.csv")}
    out = {
        name: []
        for name in (
            "effects",
            "policies",
            "remove",
            "screen",
            "switches",
            "choices",
            "interventions",
        )
    }
    detail = None
    for name, starts in [
        ("original", list(cross.ALL)),
        *((v, [k]) for k, v in FRESH.items()),
    ]:
        if logs:
            raw, traces = load(logs / f"{name}.log", starts)
        else:
            raw = {}
            traces = {}
            if name == "original":
                for r in records(folder / "choices.csv"):
                    key = int(r["seed"]), r["rule"], int(r["state"])
                    require(key not in traces, "duplicate trace")
                    traces[key] = r
        for first in starts:
            for task in TASKS:
                table = f"rows-{task.lower()}-{first}"
                data = meta[task, first if name == "original" else min(cross.ALL)]
                refs = (
                    records(source / (table + ".csv"))
                    if name == "original"
                    else [None] * N
                )
                saved = [None] * N if logs else records(folder / (table + ".csv"))
                rows, out[table] = [], []
                for seed, old, stored in zip(
                    range(first, first + N), refs, saved, strict=True
                ):
                    ref = prior(data, task, seed, old) if old else {}
                    record, compact = unpack(
                        task,
                        seed,
                        data,
                        ref,
                        raw.pop((task, seed)) if logs else None,
                        stored,
                    )
                    rows.append(record)
                    out[table].append(compact)
                    if fit == (task, seed):
                        detail = {"task": task, **record, **decompose(record)}
                    if task == "Cliff" and seed in CLIFF:
                        out["choices"].extend(verify_roots(seed, traces, record))
                        out["interventions"].extend(interventions(record))
                panel(task, first, rows, out)
        require(not raw and not traces, "unexpected evidence")
    check_previous(source, out["effects"])
    require(not fit or detail is not None, "unknown fit")
    if save:
        folder.mkdir()
    for table, rows in out.items():
        path = folder / (table + ".csv")
        if save:
            with path.open("x", newline="") as f:
                writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        else:
            require(
                records(path) == [{k: str(v) for k, v in row.items()} for row in rows],
                f"mismatch in {table}",
            )
    print(
        json.dumps(detail, indent=2)
        if fit
        else "Verified 4608 fits and all 296 traced roots."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="parent of the original cross archive")
    cli.add_argument("folder", type=Path, help="readout archive")
    cli.add_argument(
        "--fit", nargs=2, metavar=("TASK", "SEED"), help="print a decoded fit"
    )
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--save", type=Path, metavar="LOGS", help="create an archive from Rust logs"
    )
    group.add_argument(
        "--replay", type=Path, metavar="LOGS", help="compare every field with Rust logs"
    )
    args = cli.parse_args()
    review(
        args.root,
        args.folder,
        args.save or args.replay,
        bool(args.save),
        (args.fit[0], int(args.fit[1])) if args.fit else None,
    )
