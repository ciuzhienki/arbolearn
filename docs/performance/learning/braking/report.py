"""Recompute the offline braking replication. Uses only the standard library."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).with_name("records.jsonl")
STEPS = 256, 512, 1024
METHODS = "flat", "joint", "cosine"
mean = statistics.mean


def require(ok, label):
    if not ok:
        raise ValueError(label)


def vector(x, count, low, high):
    return (
        isinstance(x, list)
        and len(x) == count
        and all(type(y) in (float, int) and low <= y <= high for y in x)
    )


def check(row, panel, i, method):
    pilot = panel == "pilot"
    seed, test = (31, 913) if pilot else (6230101 + 97 * i, 8730101 + 10007 * i)
    expected = panel, i, method, seed, test
    actual = tuple(row[k] for k in ("panel", "index", "method", "seed", "evaluation"))
    require(actual == expected, (actual, expected))
    require(len(row["validation"]) == 2, "two validation splits required")
    for j, split in enumerate(row["validation"]):
        require(split["seed"] == test + (1009, 2017)[j], "wrong split")
        require(vector(split["mean"], 3, -4, 2.5), "missing validation returns")
        require(
            vector(split["steps"], 3, 32, 768)
            and all(type(x) is int for x in split["steps"]),
            "bad validation cost",
        )
        a, b, _ = split["mean"]
        best = max(range(3), key=split["mean"].__getitem__)
        require(split["stop"] is (a >= b), "noncausal early stop")
        require(
            all(type(split[k]) is int for k in ("early", "post", "guard")),
            "invalid checkpoint",
        )
        require(split["early"] == (0 if a >= b else best), "wrong checkpoint")
        require(split["post"] == best and split["guard"] in range(3), "bad selection")
    require(len(row["test"]) == 3, "wrong number of reports")
    for stage in row["test"]:
        failures = stage["failed"]
        require(
            failures == sorted(set(failures))
            and all(type(k) is int and 0 <= k < 128 for k in failures),
            "bad failed start ids",
        )
        require(
            type(stage["timeouts"]) is int
            and type(stage["steps"]) is int
            and 0 <= stage["timeouts"] <= len(failures),
            "bad timeout count",
        )
        require(
            128 <= stage["steps"] <= 128 * 24 and -4 <= stage["reward"] <= 2.5,
            "invalid test totals",
        )
    _, before, after = row["test"]
    require(
        all(type(row[k]) is int and row[k] >= 0 for k in ("raised", "lowered"))
        and row["raised"] + row["lowered"] <= 128,
        "invalid paired counts",
    )
    require(
        math.isclose(
            after["reward"] - before["reward"], row["delta"], abs_tol=1e-12, rel_tol=0
        ),
        "unexpected reward difference",
    )
    require(len(row["cross"]) == (128 if method == "flat" else 0), "bad crossed count")
    for branch in row["cross"]:
        require(vector(branch["r"], 4, -4, 2.5), "invalid crossed reward")
        require(
            vector(branch["steps"], 4, 1, 24)
            and all(type(x) is int for x in branch["steps"]),
            "invalid crossed length",
        )
        require(
            all(type(branch[k]) is bool for k in ("matched", "rng", "split"))
            and type(branch["prefix"]) is int,
            "bad split flags",
        )
        require(
            0 <= branch["prefix"] <= min(branch["steps"]) - int(branch["split"]),
            "bad prefix",
        )
        if not branch["split"]:
            require(
                len(set(branch["r"])) == 1
                and set(branch["steps"]) == {branch["prefix"]},
                "unmatched common path",
            )
    if row["cross"] and all(b["matched"] for b in row["cross"]):
        for index, stage in [(0, before), (3, after)]:
            require(
                sum(b["steps"][index] for b in row["cross"]) == stage["steps"],
                "diagonal length",
            )
            value = mean(b["r"][index] for b in row["cross"])
            require(abs(value - stage["reward"]) < 1e-12, "diagonal mismatch")
        require(
            sum(b["r"][3] > b["r"][0] for b in row["cross"]) == row["raised"],
            "wrong number of gains",
        )
        require(
            sum(b["r"][3] < b["r"][0] for b in row["cross"]) == row["lowered"],
            "wrong number of losses",
        )


def load_panel(rows, panel):
    ids = {"pilot": range(2), "a": range(12), "b": range(12, 24)}[panel]
    require(len(rows) == 3 * len(ids), "incorrect fit count")
    grouped = []
    for n, i in enumerate(ids):
        block = rows[n * 3 : n * 3 + 3]
        for j, row in enumerate(block):
            check(row, panel, i, METHODS[(j + (0 if panel == "pilot" else i)) % 3])
        models = {r["method"]: r for r in block}
        flat, joint = models["flat"], models["joint"]
        require(flat["test"][0] == joint["test"][0], "different prefix tests")
        for a, b in zip(flat["validation"], joint["validation"]):
            require(
                a["mean"][0] == b["mean"][0] and a["steps"][0] == b["steps"][0],
                "different prefix validation",
            )
        grouped.append(models)
    if panel == "pilot":

        def strip(model):
            return [
                {k: v for k, v in model[m].items() if k != "index"} for m in METHODS
            ]

        require(strip(grouped[0]) == strip(grouped[1]), "pilot not reproducible")
        return grouped[:1]
    return grouped


def stops(stage):
    return 128 - len(stage["failed"])


def load(path=DATA):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {
        "pilot": load_panel(rows[:6], "pilot"),
        "a": load_panel(rows[6:42], "a"),
        "b": load_panel(rows[42:], "b"),
    }


def chosen(row, rule, split=0):
    """Charge the latest observed stage, even if an earlier policy wins."""
    v = row["validation"][split]
    if rule in STEPS:
        return STEPS.index(rule), rule, 0, 0
    reads = 2 if rule == "early" and v["stop"] else 3
    return v[rule], STEPS[reads - 1], reads * 32, sum(v["steps"][:reads])


def stats(values):
    n = len(values)
    se = statistics.stdev(values) / math.sqrt(n) if n > 1 else None
    return {
        "mean": mean(values),
        "se": se,
        "gain": sum(x > 0 for x in values),
        "tie": values.count(0),
        "loss": sum(x < 0 for x in values),
    }


def summarize(group, method, rule, split=0):
    records = [item[method] for item in group]
    choices, steps, episodes, simulation = zip(
        *(chosen(r, rule, split) for r in records)
    )
    tests = [r["test"][k] for r, k in zip(records, choices)]
    out = {
        "stops": mean(map(stops, tests)),
        "reward": mean(t["reward"] for t in tests),
        "timeouts": mean(t["timeouts"] for t in tests),
        "escapes": mean(len(t["failed"]) - t["timeouts"] for t in tests),
        "updates": mean(steps),
        "draws": mean(steps) * 64,
        "validation_episodes": mean(episodes),
        "simulator": mean(simulation) + 4096,
        "choices": [choices.count(k) for k in range(3)],
    }
    for name, arm, stage in (
        ("fixed512", method, 1),
        ("fixed1024", method, 2),
        ("flat1024", "flat", 2),
    ):
        base = [item[arm]["test"][stage] for item in group]
        out[name] = {
            "reward": stats([t["reward"] - b["reward"] for t, b in zip(tests, base)]),
            "stops": stats([stops(t) - stops(b) for t, b in zip(tests, base)]),
        }
    if rule not in STEPS:
        out["agree"] = sum(
            a["validation"][0][rule] == a["validation"][1][rule] for a in records
        )
    return out


def diagnose(row):
    _, before, after = row["test"]
    old, new = set(before["failed"]), set(after["failed"])
    d = {
        "seed": row["seed"],
        "evaluation": row["evaluation"],
        "reward": row["delta"],
        "lost": sorted(new - old),
        "recovered": sorted(old - new),
        "stops": len(old) - len(new),
    }
    paths = row["cross"]
    if paths:
        parts = []
        for entry in paths:
            aa, ab, ba, bb = entry["r"]
            first = (ba - aa + bb - ab) / 2
            # Each fork executes one prefix, two actions, and up to four tails.
            steps = entry["prefix"]
            if entry["split"]:
                steps += 2 + sum(s - entry["prefix"] - 1 for s in entry["steps"])
            parts.append((first, bb - aa - first, bb - ba - ab + aa, steps))
        first, later, interaction, cost = zip(*parts)
        d.update(
            mismatches=sum(not p["matched"] for p in paths),
            rng_mismatches=sum(not p["rng"] for p in paths),
            forks=sum(p["split"] for p in paths),
            first=mean(first),
            later=mean(later),
            interaction=mean(interaction),
            diagnostic_steps=sum(cost),
        )
    return d


def panel_summary(group):
    result = {}
    for method in METHODS:
        rows = [item[method] for item in group]
        diag = [diagnose(row) for row in rows]
        out = {"fits": diag}
        for rule in (*STEPS, "early", "post", "guard"):
            out[str(rule)] = summarize(group, method, rule)
        for rule in ("early", "post", "guard"):
            out[rule + "_replica"] = summarize(group, method, rule, 1)
        if method == "flat":
            out["cross"] = {
                k: stats([d[k] for d in diag])
                for k in ("first", "later", "interaction")
            }
        result[method] = out
    sim = 4096 * len(group)
    for row in (record for fit in group for record in fit.values()):
        sim += sum(sum(v["steps"]) for v in row["validation"])
        sim += sum(t["steps"] for t in row["test"])
    result["cost"] = {
        "fits": 3 * len(group),
        "updates": 3 * len(group) * 1024,
        "draws": 3 * len(group) * 1024 * 64,
        "simulator": sim + sum(x["diagnostic_steps"] for x in result["flat"]["fits"]),
        "diagnostic_steps": sum(x["diagnostic_steps"] for x in result["flat"]["fits"]),
    }
    return result


def summarize_all(panels):
    groups = {**panels, "pooled": panels["a"] + panels["b"]}
    summary = {name: panel_summary(group) for name, group in groups.items()}
    summary["actual_cost"] = {
        key: summary["pooled"]["cost"][key] + 2 * summary["pilot"]["cost"][key]
        for key in summary["pooled"]["cost"]
    }
    return summary


def failures(panels, seed, output):
    """One row per fit, method and test start with a failure at any stage."""
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "panel",
            "seed",
            "evaluation",
            "method",
            "start",
            "failed256",
            "failed512",
            "failed1024",
        ]
    )
    seen = False
    for panel, group in panels.items():
        for models in group:
            for method, row in models.items():
                if seed is not None and row["seed"] != seed:
                    continue
                seen = True
                failed = [set(s["failed"]) for s in row["test"]]
                for i in sorted(set.union(*failed)):
                    writer.writerow(
                        [
                            panel,
                            row["seed"],
                            row["evaluation"],
                            method,
                            i,
                            *(int(i in ids) for ids in failed),
                        ]
                    )
    require(seen, "unknown training seed")


def effect(result, key="reward", places=3):
    d = result[key]
    return f"{d['mean']:+.{places}f} ± {d['se']:.{places}f}"


def tables(summary):
    decay = []
    crossed = []
    for panel in ("a", "b", "pooled"):
        f = summary[panel]["flat"]
        name = panel.capitalize()
        delta = f["1024"]["fixed512"]
        r = delta["reward"]

        fits = f["fits"]
        lost = sum(len(fit["lost"]) for fit in fits)
        recovered = sum(len(fit["recovered"]) for fit in fits)
        decay.append(
            f"| {name} | {effect(delta)} | {r['gain']} / {r['tie']} / {r['loss']} | "
            f"{effect(delta, 'stops', 2)} | {lost} / {recovered} |"
        )
        forks = sum(row["forks"] for row in fits)
        unmatched = sum(row["mismatches"] for row in fits)
        rng = sum(row["rng_mismatches"] for row in fits)
        d = f["cross"]
        crossed.append(
            f"| {name} | {forks} | {unmatched} / {rng} | {effect(d, 'first')} | "
            f"{effect(d, 'later')} | {effect(d, 'interaction')} |"
        )
    yield decay
    yield crossed

    fixed = []
    chosen_rows = []
    costs = []
    for method in METHODS:
        results = summary["pooled"][method]
        for stage in STEPS:
            r = results[str(stage)]
            fixed.append(
                f"| {method.capitalize()} | {stage:,} | {r['reward']:.4f} | {r['stops']:.2f} | "
                f"{r['timeouts']:.2f} | {r['escapes']:.2f} | {effect(r['flat1024'])} |"
            )
        for rule in ("early", "post"):
            r = results[rule]
            repeated = results[rule + "_replica"]
            picks = " / ".join(map(str, r["choices"]))
            chosen_rows.append(
                f"| {method.capitalize()} {rule} | {r['reward']:.4f} | {repeated['reward']:.4f} | "
                f"{r['stops']:.2f} | {effect(r['fixed512'])} | {effect(r['fixed1024'])} |"
            )
            costs.append(
                f"| {method.capitalize()} {rule} | {r['updates']:,.1f} | "
                f"{r['validation_episodes']:.1f} | {r['simulator'] - 4096:.1f} | {picks} | {r['agree']} |"
            )
    yield fixed
    yield chosen_rows
    yield costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--json", action="store_true", help="print full seed and cost summaries"
    )
    modes.add_argument(
        "--failures",
        nargs="?",
        const="all",
        metavar="SEED",
        help="emit a CSV for every adverse start or a single training seed",
    )
    args = parser.parse_args()
    panels = load(args.input)
    if args.failures is not None:
        seed = None if args.failures == "all" else int(args.failures)
        failures(panels, seed, sys.stdout)
        return
    summary = summarize_all(panels)
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        for rows in tables(summary):
            print(*rows, "", sep="\n")
        print("Study cost", summary["actual_cost"])


if __name__ == "__main__":
    main()
