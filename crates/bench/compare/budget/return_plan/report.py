"""Summarize paired fits from the two ignored Rust tests using the standard library."""

import csv
from collections import defaultdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev
from sys import argv

RULES = ("A", "AB", "AC", "MU", "MS", "LU", "LS", "ES")
PAIRS = (
    ("MS", "MU"),
    ("MU", "LU"),
    ("MS", "LS"),
    ("MS", "AC"),
    ("MU", "AC"),
    ("ES", "MS"),
    ("AC", "AB"),
)
METRICS = ("j8", "j128", "loss", "upside")


def parse(path, first):
    header = {}
    fits = defaultdict(dict)
    with path.open() as source:
        for line in source:
            if not line.startswith(("fit,", "arm,")):
                continue
            tag, task, seed, *values = line.strip().split(",")
            if task == "task":
                assert tag not in header
                header[tag] = values
                continue
            row = dict(zip(header[tag], values, strict=True))
            name = row.pop("rule", "fit")
            group = fits[task, int(seed)]
            assert name not in group
            numbers = {
                k: float(v) for k, v in row.items() if not k.startswith("policy")
            }
            assert all(isfinite(x) for x in numbers.values())
            if tag == "arm":
                assert name in RULES
                for budget in (8, 128):
                    policy = row[f"policy{budget}"]
                    baseline = group.get("A", row)[f"policy{budget}"]
                    assert (
                        sum(x != y for x, y in zip(policy, baseline, strict=True))
                        == numbers[f"change{budget}"]
                    )
                    numbers[f"policy{budget}"] = policy
                numbers["loss"] = max(0.0, numbers["j8"] - numbers["j128"])
                numbers["upside"] = max(0.0, numbers["j128"] - numbers["j8"])
            group[name] = numbers
    assert len(fits) == 768
    for task in ("Lake", "Cliff", "Contracts"):
        rows = [fits[task, seed] for seed in range(first, first + 256)]
        for record in rows:
            assert set(record) == {"fit", *RULES}
            info = record["fit"]
            assert info["roots"] > 0
            assert info["draws"] == {"Lake": 704, "Cliff": 2368, "Contracts": 128}[task]
            assert info["paths"] == {"Lake": 176, "Cliff": 592, "Contracts": 64}[task]
            for p in "use":
                assert abs(sum(info[p + str(2**i)] for i in range(8)) - 1) < 1e-12
            if task == "Contracts":
                assert info["inner"] == info["chance"] == 0
                assert record["MS"] == record["MU"] and record["LS"] == record["LU"]
            info["gap_u"] = info["U_MS"] - info["U_MU"]
            info["gap_s"] = info["S_MU"] - info["S_MS"]
        yield {"first": first, "task": task}, rows


def paired(out, name, values, first):
    out[name] = fmean(values)
    out[name + "_se"] = stdev(values) / sqrt(len(values))
    out[name + "_negative"] = sum(x < -1e-9 for x in values)
    out[name + "_positive"] = sum(x > 1e-9 for x in values)
    out[name + "_min"] = min(values)
    out[name + "_seed"] = first + values.index(min(values))


def report(directory):
    tables = defaultdict(list)
    for name, first in (("description", 31_834_000), ("confirmation", 31_835_000)):
        for key, rows in parse(directory / (name + ".log"), first):
            for seed, record in enumerate(rows, first):
                score = {"seed": seed}
                for field in ("gap_u", "gap_s", "tv_u", "tv_s"):
                    score[field] = record["fit"][field]
                for arm in RULES:
                    for budget in (8, 128):
                        score[f"{arm}_{budget}"] = record[arm][f"j{budget}"]
                tables[f"scores-{key['task'].lower()}-{first}"].append(score)
            fit = key.copy()
            for field in rows[0]["fit"]:
                values = [r["fit"][field] for r in rows]
                if field.startswith("gap_"):
                    paired(fit, field, values, first)
                else:
                    fit[field] = fmean(values)
            tables["fits"].append(fit)
            for arm in RULES:
                out = key | {"arm": arm}
                for field in rows[0][arm]:
                    if not field.startswith("policy"):
                        out[field] = fmean(r[arm][field] for r in rows)
                out["losing"] = sum(r[arm]["loss"] > 1e-9 for r in rows)
                tables["arms"].append(out)
            for a, b in [(arm, "A") for arm in RULES[1:]] + list(PAIRS):
                out = key | {"arm": a, "reference": b}
                for field in METRICS:
                    sign = -1 if field == "loss" else 1
                    paired(
                        out,
                        "saved" if field == "loss" else field,
                        [sign * (r[a][field] - r[b][field]) for r in rows],
                        first,
                    )
                out["no_long_gain"] = sum(
                    r[a]["loss"] + 1e-9 < r[b]["loss"]
                    and r[a]["j128"] <= r[b]["j128"] + 1e-9
                    for r in rows
                )
                assert (
                    abs(out["j128"] - (out["j8"] + out["upside"] + out["saved"]))
                    < 1e-10
                )
                tables["paired"].append(out)
            cases = key.copy()
            for arm in RULES:
                for field in ("j8", "j128", "loss"):
                    bad = [
                        (
                            r[arm][field] > 1e-9
                            if field == "loss"
                            else r[arm][field] + 1e-9 < r["A"][field]
                        )
                        for r in rows
                    ]
                    cases[f"{arm}_{field}"] = (
                        f"{sum(1 << i for i, x in enumerate(bad) if x):064x}"
                    )
            tables["cases"].append(cases)
    for name, table in tables.items():
        with (directory / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, list(table[0]), lineterminator="\n")
            writer.writeheader()
            if name.startswith("scores-"):
                writer.writerows(table)
                continue
            for row in table:
                writer.writerow(
                    {
                        k: f"{v:.12g}" if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )


if __name__ == "__main__":
    report(Path(argv[1]))
