"""Rebuild the exact tables or compare them with a fresh integration."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from integrate import evaluate
from skills import BUDGETS, CASES, METHODS

HERE = Path(__file__).resolve().parent
FIELDS = ["reward", "regret", "wrong", "severe", "fall", "dash", "variance"]


def average(values):
    return sum(values) / len(values) if values[0] is not None else None


def means(records):
    return tuple(average(items) for items in zip(*records, strict=True))


def tuning():
    lock = {}
    trace = [
        [
            "profile",
            "budget",
            "method",
            "guard",
            "dev_mean",
            "rank",
            "validation_mean",
            "chosen",
        ]
    ]
    for name, p in CASES.items():
        for n in BUDGETS:
            for m in (*METHODS[:3], "Fixed"):
                options = (0, 1) if m == "Fixed" else (n // 2, n // 4, 3 * n // 4)
                dev = {
                    k: average([evaluate(name, q, m, n, k)[0] for q in p.dev])
                    for k in options
                }
                rank = sorted(options, key=dev.get, reverse=True)
                valid = {
                    k: average([evaluate(name, q, m, n, k)[0] for q in p.valid])
                    for k in options
                    if k in rank[:2]
                }
                chosen = lock[name, n, m] = max(valid, key=valid.get)
                for k in options:
                    trace.append(
                        [
                            name,
                            n,
                            m,
                            k,
                            dev[k],
                            rank.index(k) + 1,
                            valid.get(k),
                            int(k == chosen),
                        ]
                    )
    return lock, trace


def paid(m, n, k, t):
    if m == "Fixed":
        return 0, 0, 0, 0
    draws = max(k, n - k) if m in ("Common", "Joint") else n
    shuffles = {"Latin": 2, "Joint": 1}.get(m, 0)
    bounded = draws - shuffles if shuffles else 0
    return n * t, draws * t, shuffles * t, bounded * t


def reports():
    selected, trace = tuning()
    prefix = ["profile", "budget", "method", "guard"]
    scores = [[*prefix, "setting", *FIELDS]]
    costs = [[*prefix, "ticks", "jitters", "permutations", "swaps", "deploy_ticks"]]
    profiles = [[*prefix, "rule", *FIELDS]]
    totals = [["budget", "method", "rule", *FIELDS]]
    checks = [
        [
            "budget",
            "equal_iid",
            "tuned_iid",
            "tuned_common",
            "tuned_fixed",
            "worse_regret",
            "worse_falls",
            "worse_severe",
            "passed",
        ]
    ]
    for n in BUDGETS:
        whole = defaultdict(list)
        for name, p in CASES.items():
            for m in (*METHODS, "Fixed"):
                options = (
                    (n // 2,)
                    if m == "Joint"
                    else (0, 1)
                    if m == "Fixed"
                    else (n // 2, n // 4, 3 * n // 4)
                )
                for k in options:
                    row = [name, n, m, k]
                    costs.append([*row, *paid(m, n, k, p.ticks), p.ticks])
                    values = []
                    for q in p.test:
                        v = evaluate(name, q, m, n, k)
                        values.append(v)
                        scores.append([*row, q, *v])
                    for rule, include in (
                        ("equal", m != "Fixed" and k == n // 2),
                        ("tuned", k == selected.get((name, n, m))),
                    ):
                        if include:
                            mean = means(values)
                            profiles.append([*row, rule, *mean])
                            whole[m, rule].append(mean)
        results = {key: means(rows) for key, rows in whole.items()}
        totals.extend([n, m, rule, *values] for (m, rule), values in results.items())
        gains = [
            results["Latin", rule][1] < results[m, rule][1]
            for m, rule in [
                ("IID", "equal"),
                ("IID", "tuned"),
                ("Common", "tuned"),
                ("Fixed", "tuned"),
            ]
        ]
        comparisons = list(
            zip(whole["Latin", "tuned"], whole["IID", "tuned"], strict=True)
        )
        losses = [sum(a[j] > b[j] for a, b in comparisons) for j in (1, 4, 3)]
        checks.append(
            [n, *map(int, gains), *losses, int(all(gains) and not any(losses))]
        )
    return {
        "choices": trace,
        "matrix": scores,
        "costs": costs,
        "profiles": profiles,
        "summary": totals,
        "checks": checks,
    }


def format_cell(x):
    if x is None:
        return "NA"
    if isinstance(x, (str, int)):
        return str(x)
    return f"{float(x):.10g}"


def source():
    files = ("protocol.md", "skills.py", "integrate.py", "review.py", "test_strata.py")
    return "".join(
        f"{hashlib.sha256((HERE / f).read_bytes()).hexdigest()}  {f}\n" for f in files
    )


def run(export=None):
    if source() != (HERE / "source.sha256").read_text():
        raise ValueError("source inventory changed")
    if export is not None:
        export.mkdir(parents=True, exist_ok=True)
        if any(export.iterdir()):
            raise ValueError("empty export directory required")
    for stem, lines in reports().items():
        body = "".join("\t".join(map(format_cell, row)) + "\n" for row in lines)
        name = stem + ".tsv"
        if export is None:
            if (HERE / name).read_bytes() != body.encode():
                raise ValueError(f"disagreement in {name}")
        else:
            (export / name).write_bytes(body.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    run(parser.parse_args().export)
    print("Recomputed all exact deployment, selection, and cost tables.")
