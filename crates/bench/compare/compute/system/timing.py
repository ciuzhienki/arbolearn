# usage: python3 -BS timing.py --records DIR
"""Audit the fixed CPU tables independently. Extra timing breakdowns are descriptive."""

import argparse
import csv
import hashlib
import json
import lzma
import math
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
KEY = ("arch", "task", "length", "models", "reference", "candidate")
SPLITS = {"develop": (0, 2), "validation": (2, 6), "a": (6, 22), "b": (22, 38)}
HOSTS = ("x86_64", "aarch64")


def require(test, message):
    if not test:
        raise ValueError(message)


def checked_files(folder, manifest, suffix):
    expected = {f"{arch}-{panel}.{suffix}" for arch in HOSTS for panel in SPLITS}
    hashes = {}
    for line in (HERE / manifest).read_text().splitlines():
        digest, name = line.split()
        require(name not in hashes, "duplicate digest")
        hashes[name] = digest
    require(
        not folder.is_symlink()
        and set(hashes) == expected == {x.name for x in folder.iterdir()},
        f"incomplete {manifest}",
    )
    for name in expected:
        source = folder / name
        require(
            source.is_file()
            and not source.is_symlink()
            and hashes[name] == hashlib.sha256(source.read_bytes()).hexdigest(),
            f"changed {name}",
        )


def contrasts(arch, row):
    if row["kind"] == "fit":
        task = row["case"]["task"]
        horizon = row["case"]["steps"]
        for count in (1, 2):
            methods = [t for t in row["timings"] if t["models"] == count]
            common = row["data_ns"] + sum(row["weights_ns"][:count])
            yield (
                (arch, task, str(horizon), str(count), "cursor", "cache"),
                methods,
                common,
            )
    else:
        task = "search" if row["search"] else "uniform"
        for method in ("direct", "batch", "pool"):
            key = (arch, task, str(row["horizon"]), "0", method, "block")
            yield key, row["timings"], row["calibration_ns"]


def measure(methods, reference, candidate, common):
    order = [t["path"] for t in methods]
    require(len(set(order)) == len(order), "duplicate timing")
    if candidate == "cache":
        require(len(order) == 3 and order[-1] == "repeat", "misplaced repeat")
    baseline, alternative = order.index(reference), order.index(candidate)

    def ratio(field, charge):
        return Fraction(
            methods[baseline][field] + charge, methods[alternative][field] + charge
        )

    return {
        "first": baseline < alternative,
        "ratio": ratio("elapsed", 0),
        "charged": ratio("elapsed", common),
        "both": ratio("total", common) if candidate == "block" else None,
        "repeat": Fraction(methods[baseline]["elapsed"], methods[2]["elapsed"])
        if candidate == "cache"
        else None,
    }


def samples(folder):
    attempts = folder.with_name(folder.name + "-attempts")
    checked_files(folder, "records.sha256", "jsonl.xz")
    checked_files(attempts, "attempts.sha256", "json")
    seeds = (HERE / "seeds.txt").read_bytes()
    require(
        hashlib.sha256(seeds).hexdigest()
        == (HERE / "seeds.sha256").read_text().split()[0],
        "seed mismatch",
    )
    seeds = list(map(int, seeds.splitlines()))
    groups = defaultdict(dict)
    for arch in HOSTS:
        hardware = None
        for panel, (start, stop) in SPLITS.items():
            name = f"{arch}-{panel}"
            with lzma.open(folder / f"{name}.jsonl.xz", "rb") as stream:
                header, *rows = map(json.loads, stream)
            registered = json.loads((attempts / f"{name}.json").read_text())
            host = header["host"]
            require(
                registered == {"build": header["build"], "host": host, "panel": panel}
                and header["panel"] == panel
                and host["arch"] == arch
                and host["separate_cores"] is True
                and (hardware is None or hardware == host),
                "host, core allocation, or registration changed",
            )
            hardware = host
            require(len(rows) == 8 * (stop - start), "incomplete workload")
            for row in rows:
                require(not row.get("fallback"), "search fallback")
                if panel not in ("a", "b"):
                    continue
                seed = row.get("case", row)["seed"]
                require(seed == seeds[start + row["trial"]], "unpaired seed")
                for key, methods, charge in contrasts(arch, row):
                    group = groups[key]
                    require(seed not in group, "duplicate trial")
                    group[seed] = measure(methods, *key[-2:], charge)
    return [seeds[6:22], seeds[22:38]], groups


def limits(pairs, comparisons):
    # Bound the sum of two-sided tails by 1/20 over the whole family.
    require(pairs > 0 and comparisons > 0, "invalid family")
    rank = 0
    while (
        2 * comparisons * 20 * sum(math.comb(pairs, k) for k in range(rank + 1))
        <= 2**pairs
    ):
        rank += 1
    require(rank > 0, "insufficient precision")
    return rank


def estimate(values):
    require(len(values) == 32, "missing blind trial")
    ratios = [v["ratio"] for v in values]
    sorted_ratios = sorted(ratios)
    ordered = [[v for v in values if v["first"] == first] for first in (True, False)]
    require(all(len(group) == 16 for group in ordered), "unbalanced order")
    rank = limits(len(values), 36)
    lo, hi = sorted_ratios[rank - 1], sorted_ratios[-rank]
    a, b = median(ratios[:16]), median(ratios[16:])
    primary = {
        "pairs": len(values),
        "ratio": median(ratios),
        "lower": lo,
        "upper": hi,
        "panel_a": a,
        "panel_b": b,
        "wins": sum(x > 1 for x in ratios),
        "ties": ratios.count(1),
        "losses": sum(x < 1 for x in ratios),
        "worst": min(ratios),
        "eligible": 1,
        "faster": int(min(lo, a, b) > Fraction(21, 20)),
        "reference_first": median(v["ratio"] for v in ordered[0]),
        "candidate_first": median(v["ratio"] for v in ordered[1]),
    }
    extra = {
        "one_charged": median(v["charged"] for v in values),
        "charged_reference_first": median(v["charged"] for v in ordered[0]),
        "charged_candidate_first": median(v["charged"] for v in ordered[1]),
        "both_blocks": median(v["both"] for v in values)
        if values[0]["both"] is not None
        else None,
        "cursor_over_repeat": median(v["repeat"] for v in values)
        if values[0]["repeat"] is not None
        else None,
    }
    return primary, extra


def rows(file):
    with (HERE / file).open(newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            yield tuple(row[name] for name in KEY), row


def equal(row, key, value):
    # The primary tables store seven digits after the decimal point.
    require(
        abs(Fraction(row[key]) - value) <= Fraction(1, 20_000_000), f"changed {key}"
    )


def audit(folder):
    panels, groups = samples(folder)
    costs = dict(rows("costs.tsv"))
    require(len(groups) == len(costs) == 36, "missing comparison")
    seeds = panels[0] + panels[1]
    result = []
    for key, summary in rows("summary.tsv"):
        group = groups.pop(key)
        require(set(group) == set(seeds), "missing pairs")
        primary, extra = estimate([group[s] for s in seeds])
        for field, number in primary.items():
            equal(summary, field, number)
        cost = costs.pop(key)
        equal(cost, "with_common_ratio", extra["one_charged"])
        if extra["cursor_over_repeat"] is not None:
            equal(cost, "control_ratio", extra["cursor_over_repeat"])
        if not result:
            result.append([*KEY, *extra])
        result.append(
            [*key, *["-" if x is None else f"{float(x):.7f}" for x in extra.values()]]
        )
    require(not groups and not costs, "incomplete audit")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    try:
        csv.writer(sys.stdout, delimiter="\t", lineterminator="\n").writerows(
            audit(args.records)
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        ArithmeticError,
        lzma.LZMAError,
    ) as exc:
        parser.exit(1, f"CPU timing check failed: {exc}\n")
