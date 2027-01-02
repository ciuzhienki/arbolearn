"""Verify the CPU archives and print descriptive tables with the standard library."""

import argparse
import json
import lzma
import sys
from itertools import chain, product
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "archive"))
from _audit import SIDES, require, summarize
from archive import restore

MODES = ("eager", "plan")
BOUNDARIES = ("step", "group")
OBJECTIVES = ("ce", "soft", "mse", "joint")
SHAPES = {1: "tiny", 17: "odd", 128: "wide"}
SEEDS = range(1743101, 1743104)
METRICS = ("accuracy", "ce", "rmse", "mae")


def read(path):
    with lzma.open(path) as source:
        rows = map(json.loads, source)
        header = next(rows, {})
        require(
            header.get("format") == "supervised-pairs-v2", "need strict exit checks"
        )
        return header["hashes"], restore(chain([header], rows))


def load(root):
    hashes, eager = read(root / "eager.jsonl.xz")
    other, plan = read(root / "plan.jsonl.xz")
    require(hashes and hashes == other, "different or missing worker digests")
    return check({"eager": eager, "plan": plan})


def check(panels):
    """The archive reader validates each report, its exit code and both workers."""
    cases = {}
    fixtures = {}
    common = None
    for mode in MODES:
        for name, (report, _) in panels[mode].items():
            spec = report["spec"]
            shape = SHAPES[spec["shape"][0]]
            key = (mode, report["boundary"], spec["objective"], shape, spec["seed"])
            require(key not in cases, f"duplicate {key}")
            expected_name = f"{spec['seed']}-{spec['objective']}-{shape}-{key[1]}"
            require(name == expected_name, f"case label differs from {key}")
            cases[key] = report
            trials = report["trials"]
            require(
                report["powi"] is False
                and len(trials) == 2
                and trials[0]["order"] == trials[1]["order"][::-1]
                and all(len(t["times_ns"][s]) == 31 for t in trials for s in SIDES),
                f"wrong timing design for {key}",
            )
            first = trials[0]
            execution = report["execution"].copy()
            build = first["build"].copy()
            require(
                first["backend"] == "cpu"
                and execution["affinity"] is not None
                and execution.pop("cpu_plan", False) is (mode == "plan")
                and build.pop("cpu_plan") is (mode == "plan")
                and build["mlp_plan"] is build["cpu_fast"] is True,
                f"wrong CPU worker for {key}",
            )
            config = execution, build, first["jax"]["jax"]
            if common is None:
                common = config
            require(config == common, f"changed worker or host configuration for {key}")
            fixture = first["fixture"]
            require(
                fixtures.setdefault(key[2:], fixture) == fixture, f"input drift {key}"
            )
    expected = set(product(MODES, BOUNDARIES, OBJECTIVES, SHAPES.values(), SEEDS))
    require(cases.keys() == expected, f"incomplete CPU panel {expected ^ cases.keys()}")
    require(len(set(fixtures.values())) == len(fixtures), "reused fixture")
    return cases


def eligible(reports):
    # A failed report excludes both process pairs, even if one pair passed.
    return [r for r in reports if r["timing"] == "descriptive"]


def ratios(reports):
    return [
        [x for r in reports for x in r["paired"][metric]["ratios"]]
        for metric in ("median", "p95")
    ]


def wins(paired):
    return [len(paired[0]), *(sum(x < 1 for x in values) for values in paired)]


def timing(reports):
    paired = ratios(reports)
    if not reports:
        return [0, 0, 0] + ["-"] * 10
    values = wins(paired) + [median(x) for x in paired]
    units = reports[0]["timed_updates"] * reports[0]["spec"]["shape"][0]
    trials = [t for r in reports for t in r["trials"]]
    for side in SIDES:
        blocks = [t["times_ns"][side] for t in trials]
        stats = summarize(blocks, units)
        # Total rows over total timed seconds. This includes slow calls.
        rate = units * sum(map(len, blocks)) * 1e9 / sum(map(sum, blocks))
        peaks = [t["memory"][side].get("peak_mib") for t in trials]
        rss = "missing" if None in peaks else max(peaks)
        values.extend([stats["median_us"] / 1e3, stats["p95_us"] / 1e3, rate, rss])
    return values


def quality(reports):
    # Each seed contributes the same two pairs, including numerical failures.
    checks = [t["checks"]["129"] for r in reports for t in r["trials"]]
    objective = reports[0]["spec"]["objective"]
    metrics = {"joint": METRICS, "mse": METRICS[2:]}.get(objective, METRICS[:2])
    return [
        fmean(c[s]["quality"][m] for c in checks) if m in metrics else "-"
        for m in METRICS
        for s in SIDES
    ]


def row(*values):
    print(*(f"{x:.9g}" if isinstance(x, float) else x for x in values), sep="\t")


def tables(cases):
    row(
        "mode",
        "boundary",
        "passed",
        "reports",
        "eligible_pairs",
        "rust_p50_lower",
        "rust_p95_lower",
    )
    for mode, boundary in product(MODES, BOUNDARIES):
        reports = [r for k, r in cases.items() if k[:2] == (mode, boundary)]
        passed = eligible(reports)
        row(mode, boundary, len(passed), len(reports), *wins(ratios(passed)))

    print()
    prefix = ("mode", "boundary", "objective", "shape")
    row(*prefix, "seed", "failed_pair", "failed_checks", "labels_changed_at_129")
    for key, report in sorted(cases.items()):
        for i, trial in enumerate(report["trials"], 1):
            checks = trial["checks"]
            bad = [n for n, c in checks.items() if not c["close"]]
            if bad:
                row(*key, i, ",".join(bad), checks["129"].get("disagreements", "-"))

    print()
    row(
        *prefix,
        "eligible_pairs",
        "rust_p50_lower",
        "rust_p95_lower",
        "paired_p50_ratio",
        "paired_p95_ratio",
        *(
            f"{s}_{m}"
            for s in SIDES
            for m in ("p50_ms", "p95_ms", "rows_s", "peak_mib")
        ),
        *(f"{s}_{m}_129_all" for m in METRICS for s in SIDES),
    )
    for key in product(MODES, BOUNDARIES, OBJECTIVES, SHAPES.values()):
        reports = [cases[(*key, seed)] for seed in SEEDS]
        row(*key, *timing(eligible(reports)), *quality(reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=HERE)
    root = parser.parse_args().directory
    tables(load(root))
