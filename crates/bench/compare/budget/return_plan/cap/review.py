"""Check decision horizons, replay the ordinary and fitted controls, and score policies."""

import argparse
import csv
import json
import math
import sys
from functools import cache
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / "cross"), str(BASE / "readout")]
import audit as cross
from audit import TASKS, TOL, WEIGHTS, N, mean_se, records, require, valid_policy
from truth import reset_return, transition

OLD = {31843000: "replay_a", 31844000: "replay_b"}
FRESH = {31847000: "fresh_a", 31848000: "fresh_b"}
FIXED = ("trust", "draws", "roots", "initial_batches", "visits", "paths")
WORK = tuple(f"{a}_{k}" for a in "amc" for k in ("rows", "batches", "depth", "chance"))
SHIFTS = ("noise", "allocation", "revalued", "moved")
CHANGED = (*SHIFTS, "scale_only", "lost_lead")
READS = ("A", "pA", "M", "pM", "C", "pC")
FIELDS = (
    "seed",
    *FIXED,
    "transitions",
    *WEIGHTS,
    "horizon",
    *WORK,
    "cuts",
    *READS,
    *SHIFTS,
    "evidence",
)


def load(path, first):
    fits = {}
    header = False
    with path.open() as source:
        for line in source:
            if not line.startswith("cap,"):
                continue
            _, task, *values = line.strip().split(",")
            if task == "task":
                require(not header and tuple(values) == FIELDS, "invalid header")
                header = True
                continue
            row = dict(zip(FIELDS, values, strict=True))
            seed = int(row["seed"])
            require(
                header and task in TASKS and first <= seed < first + N, "unknown fit"
            )
            require((task, seed) not in fits, "duplicate fit")
            fits[task, seed] = row
    require(len(fits) == len(TASKS) * N, "missing fits")
    return fits


def verify_work(task, row):
    weights = [row[k] for k in WEIGHTS]
    require(min(weights) >= 0 and abs(math.fsum(weights) - 1) < 1e-12, "invalid mass")
    last = max(1 << i for i, w in enumerate(weights) if w > 0)
    require(row["horizon"] == last, "wrong last positive weight")
    roots, paths = row["roots"], row["paths"]
    require(row["initial_batches"] == 1 and row["visits"] == roots * 128, "budget")
    require(paths <= row["transitions"] <= 128 * paths, "invalid training work")
    for a in "amc":
        rows, batches, depth, chance = (
            row[a + "_" + k] for k in ("rows", "batches", "depth", "chance")
        )
        width = 8 if task == "Contracts" else 4
        require(width * roots <= rows <= row["visits"], "invalid recurrent rows")
        require(1 <= batches <= rows and 1 <= depth <= 128, "invalid batches or depth")
        # The last sampled outcome can end the path before another decision.
        require(0 <= chance <= row["visits"] * (depth + 1), "invalid chance visits")
        require((chance == 0) == (task == "Contracts"), "wrong chance model")
    require(0 <= row["cuts"] <= row["c_rows"], "invalid cut count")
    require(row["c_depth"] <= last, "passed the decision cap")
    require((row["cuts"] > 0) == (row["c_depth"] == last), "missing cutoff")
    for k in SHIFTS[:3]:
        require(0 <= row[k] <= roots, "invalid root count")
    require(row["allocation"] <= row["moved"] <= row["allocation"] * 128, "allocation")
    if not row["cuts"]:
        require(not any(row[k] for k in SHIFTS), "changed evidence without a cut")
        for k in ("rows", "batches", "depth", "chance"):
            require(row["m_" + k] == row["c_" + k], "changed work without a cut")
        require(row["pM"] == row["pC"], "changed play without a cut")


def verify_choices(task, row, detail=None):
    """Recover both played actions from the changed roots' final visit leaders."""
    before, after = row["pM"], row["pC"]
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    traces = row["evidence"].split("|") if row["evidence"] else []
    counts = dict.fromkeys(CHANGED, 0)
    for state, trace in zip(changed, traces, strict=True):
        s, u, v, m, c, *data = trace.split(":")
        require(int(s) == state, "wrong changed state")
        scales = [float(x) for x in (u, v, m, c)]
        require(all(math.isfinite(x) and x > 0 for x in scales), "invalid multiplier")
        width = 8 if task == "Contracts" else 4
        require(len(data) == 5 * width, "incomplete root trace")
        prior = list(map(float, data[::5]))
        require(min(prior) > 0 and abs(math.fsum(prior) - 1) <= 2**-24, "prior mass")
        actions = []
        for offset, policy, unit, scale in zip(
            (1, 3), (before, after), scales[:2], scales[2:], strict=True
        ):
            visits = list(map(int, data[offset::5]))
            q = list(map(float, data[offset + 1 :: 5]))
            require(min(visits) > 0 and sum(visits) == 128, "invalid visits")
            require(
                math.isclose(scale, unit * math.sqrt(max(visits)), rel_tol=1e-12),
                "readout multiplier inconsistent with the noise estimate",
            )
            logits = [scale * x + math.log(p) for x, p in zip(q, prior, strict=True)]
            require(all(map(math.isfinite, logits)), "invalid scores")
            i = int(policy[state])
            leaders = [j for j, n in enumerate(visits) if n == max(visits)]
            require(i in leaders, "play was not a visit leader")
            margin = max(logits[j] for j in leaders) - logits[i]
            require(margin <= TOL * (1 + abs(logits[i])), "inconsistent play")
            actions.append((visits, q))
        (nx, x), (ny, y) = actions
        counts["noise"] += abs(scales[0] - scales[1]) > TOL * max(1, *scales[:2])
        counts["allocation"] += nx != ny
        counts["revalued"] += any(abs(a - b) > TOL for a, b in zip(x, y, strict=True))
        counts["moved"] += sum(abs(a - b) for a, b in zip(nx, ny, strict=True)) // 2
        counts["scale_only"] += nx == ny and x == y and scales[2] != scales[3]
        counts["lost_lead"] += ny[int(before[state])] < max(ny)
        if detail is not None:
            item = {"state": state, "prior": prior}
            for k, arm in enumerate("MC"):
                visits, values = actions[k]
                item[arm] = {
                    "played": int(row["p" + arm][state]),
                    "unit_scale": scales[k],
                    "play_scale": scales[k + 2],
                    "visits": visits,
                    "q": values,
                }
            detail.append(item)
    for key in SHIFTS:
        require(counts[key] <= row[key], "changed roots exceed totals")
    return counts


def decode(task, seed, data, control, old=None, *, compact=False):
    row = {}
    for k in FIELDS:
        val = data[k]
        if k == "evidence" or k in READS[1::2]:
            if compact and k != "evidence" and val in READS[::2]:
                require("p" + val in row, "forward policy reference")
                val = row["p" + val]
        else:
            val = (float if k in ("trust", *WEIGHTS, *READS[::2]) else int)(val)
            require(math.isfinite(val), "nonfinite data")
        row[k] = val
    require(row["seed"] == seed, "wrong seed")
    for k in ("draws", "roots", "paths", "trust"):
        require(row[k] == float(control[k]), "changed task or calibration")
    verify_work(task, row)
    scores = {}
    for arm in "AMC":
        policy = row["p" + arm]
        require(valid_policy(task, policy), "illegal policy")
        require(scores.setdefault(policy, row[arm]) == row[arm], "conflicting score")
        require(abs(reset_return(task, seed, policy) - row[arm]) <= TOL, "wrong return")
    if old:
        require(int(old["seed"]) == seed, "misaligned reference")
        ref = cross.decode(task, seed, control | old, compact=True)
        for k in ("transitions", "a_rows", "m_rows", *WEIGHTS):
            require(row[k] == ref[k], "changed fit or inference work")
        for arm in "AM":
            require(row[arm] == ref["P" + arm], "changed control return")
            require(row["p" + arm] == ref["pP" + arm], "changed control policy")
    row["changed"] = verify_choices(task, row)
    return row


def encode(row):
    record = {k: row[k] for k in FIELDS if k not in FIXED}
    seen = {}
    for arm in "AMC":
        policy = row["p" + arm]
        record["p" + arm] = seen.get(policy, policy)
        seen.setdefault(policy, arm)
    return record


@cache
def discounted_visits(cliff, policy, marked):
    """Use an indicator reward on every visit to a marked grid state."""
    live = {s: i for i, s in enumerate(s for s, a in enumerate(policy) if a != "x")}
    rows = []
    for s in live:
        _, *steps = transition(cliff, s, int(policy[s]))
        rows.append((int(s in marked), *(live.get(t, len(live)) for t in steps)))
    values = [0.0] * (len(rows) + 1)
    for _ in range(512):
        prev = values
        values = [r + 0.3 * (prev[a] + prev[b] + prev[c]) for r, a, b, c in rows]
        values.append(0.0)
        if prev == values:
            break
    return values[live[36 if cliff else 0]]


def exposure(task, baseline, candidate):
    if baseline == candidate:
        return 0.0
    if task == "Contracts":
        return 1.0
    marked = tuple(i for i, a in enumerate(candidate) if a != baseline[i])
    return discounted_visits(task == "Cliff", candidate, marked)


def cliff_cost(policy, score):
    """A step costs one. Falling adds 99 and sends the agent back to reset."""
    live = tuple(s for s, a in enumerate(policy) if a != "x")
    steps = discounted_visits(True, policy, live)
    risky = {}
    falls = 0.0
    for s in live:
        reward = transition(True, s, int(policy[s]))[0]
        if reward < -1:
            risky[s] = discounted_visits(True, policy, (s,))
            falls += risky[s] * (-reward - 1) / 99
    require(abs(steps + 99 * falls + score) <= TOL, "unexplained Cliff cost")
    return {"steps": steps, "falls": falls, "risky_visits": risky}


def pair(task, row, arm, base):
    a, b = row["p" + arm], row["p" + base]
    moves = sum(x != y for x, y in zip(a, b, strict=True))
    visits = exposure(task, b, a)
    delta = row[arm] - row[base]
    require(0 <= visits <= 10 + TOL and (visits or abs(delta) <= TOL), "exposure")
    return {"delta": delta, "moves": moves, "exposure": visits}


def by_horizon(task, first, rows):
    """Describe the observed support. Each fit contributes to just one depth."""
    for h in sorted({r["horizon"] for r in rows}):
        group = [r for r in rows if r["horizon"] == h]
        delta = [r["C"] - r["M"] for r in group]
        yield {
            "task": task,
            "first": first,
            "horizon": h,
            "fits": len(group),
            "hit": sum(r["cuts"] > 0 for r in group),
            "fewer": sum(r["c_rows"] < r["m_rows"] for r in group),
            "saved": fmean(r["m_rows"] - r["c_rows"] for r in group),
            "flips": sum(r["pM"] != r["pC"] for r in group),
            "wins": sum(d > TOL for d in delta),
            "losses": sum(d < -TOL for d in delta),
        }


def summarize(task, first, rows, out):
    key = {"task": task, "first": first}
    meta = key.copy()
    for k in FIXED:
        (meta[k],) = {r[k] for r in rows}
    for k in ("transitions", *WORK, "cuts", "A", "M", "C"):
        meta[k] = fmean(r[k] for r in rows)
    for a in "amc":
        meta[a + "_max"] = max(r[a + "_depth"] for r in rows)
    for k in SHIFTS:
        meta[k] = sum(r[k] for r in rows)
    for k in CHANGED:
        meta["changed_" + k] = sum(r["changed"][k] for r in rows)
    savings = [r["m_rows"] - r["c_rows"] for r in rows]
    saved, se = mean_se(savings)
    meta.update(
        hit=sum(r["cuts"] > 0 for r in rows),
        saved=saved,
        saved_se=se,
        fraction=saved / meta["m_rows"],
        fewer=sum(v > 0 for v in savings),
        more=sum(v < 0 for v in savings),
        flips=sum(r["pM"] != r["pC"] for r in rows),
    )
    meta["pass"] = saved > 0 and meta["flips"] == 0
    out["panels"].append(meta)
    for arm, base in ("CM", "CA", "MA"):
        diffs = [pair(task, r, arm, base) for r in rows]
        values = [d["delta"] for d in diffs]
        mean, se = mean_se(values)
        losses = [first + i for i, v in enumerate(values) if v < -TOL]
        out["paired"].append(
            key
            | {
                "arm": arm,
                "base": base,
                "mean": mean,
                "se": se,
                "downside": fmean(max(-v, 0.0) for v in values),
                "wins": sum(v > TOL for v in values),
                "losses": len(losses),
                "min": min(values),
                "min_seed": first + values.index(min(values)),
                "max": max(values),
                "max_seed": first + values.index(max(values)),
                "flips": sum(d["moves"] > 0 for d in diffs),
                "moves": sum(d["moves"] for d in diffs),
                "reached": sum(d["exposure"] > 0 for d in diffs),
                "exposure": fmean(d["exposure"] for d in diffs),
                "losing_seeds": " ".join(map(str, losses)),
            }
        )


def review(root, folder, logs=None, save=False, fit=None):
    def panel_info(path):
        return {(x["task"], int(x["first"])): x for x in records(path / "panels.csv")}

    controls = panel_info(root / "cross")
    meta = {} if logs else panel_info(folder)
    result = {"panels": [], "paired": [], "horizons": []}
    detail = None
    for first, name in (OLD | FRESH).items():
        raw = load(logs / f"{name}.log", first) if logs else {}
        for task in TASKS:
            table = f"rows-{task.lower()}-{first}"
            control = controls[task, first if first in OLD else min(OLD)]
            refs = (
                records(root / "cross" / f"{table}.csv") if first in OLD else [None] * N
            )
            saved = [None] * N if logs else records(folder / f"{table}.csv")
            rows = []
            for seed, ref, archived in zip(
                range(first, first + N), refs, saved, strict=True
            ):
                source = raw[task, seed] if logs else meta[task, first] | archived
                row = decode(task, seed, source, control, ref, compact=not logs)
                rows.append(row)
                if task == "Cliff" and (row["pM"] != row["pC"] or fit == (task, seed)):
                    row["cliff_cost"] = {
                        a: cliff_cost(row["p" + a], row[a]) for a in "MC"
                    }
                if fit == (task, seed):
                    detail = {"task": task, **row, "evidence": []}
                    verify_choices(task, row, detail["evidence"])
                    for arm, base in ("CM", "CA", "MA"):
                        detail[f"{arm}_minus_{base}"] = pair(task, row, arm, base)
            summarize(task, first, rows, result)
            result["horizons"].extend(by_horizon(task, first, rows))
            result[table] = [encode(row) for row in rows]
    require(not fit or detail, "unknown fit")
    if save:
        folder.mkdir()
    for table, rows in result.items():
        path = folder / f"{table}.csv"
        if save:
            with path.open("x", newline="") as target:
                writer = csv.DictWriter(target, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        else:
            require(
                records(path) == [{k: str(v) for k, v in r.items()} for r in rows],
                f"mismatch in {table}",
            )
    print(
        json.dumps(detail, indent=2)
        if detail
        else "Verified 3072 fits and 9216 policy returns."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="parent of the cross archive")
    parser.add_argument("folder", type=Path, help="decision cap archive")
    parser.add_argument("--fit", nargs=2, metavar=("TASK", "SEED"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, metavar="LOGS", help="create from Rust logs")
    mode.add_argument(
        "--replay", type=Path, metavar="LOGS", help="check against Rust logs"
    )
    args = parser.parse_args()
    review(
        args.root,
        args.folder,
        args.save or args.replay,
        bool(args.save),
        (args.fit[0], int(args.fit[1])) if args.fit else None,
    )
