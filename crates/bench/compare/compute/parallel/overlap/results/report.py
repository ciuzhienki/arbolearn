"""Recheck a development collection and write compact aggregate tables."""
# usage: report.py --records RUN --output NEW_DIR [--replay-executable FILE]

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = "90fa4bea42e7c4b343d191000c5acc30213b0317392c0a8bed4fa6fd3c422a29"
RECEIPT = "aa81eaf41763bc67f06dc41d4a812724c838ada216927425f8e95a9fc8dfd426"
INPUT = "67292ee52fe7c65ad8be70d45256d6390e723b4eaf2e9e0a2ce3e9f2462d0407"
SCORES = "c1d0b048ae50433c4a8ad006fd10435f5439201ce15386a7d26472532bee788b"
GROUPS = {"passive": 12, "active": 148, "candidate_pairs": 6, "vs_direct": 40}
FILES = ("methods.tsv", "comparisons.tsv", "slices.tsv", "centers.tsv", "timing.tsv")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def entries(path):
    return {
        name: sha
        for sha, name in (
            line.split("  ", 1) for line in path.read_text("ascii").splitlines()
        )
    }


def materials():
    plan = ROOT / "development.sha256"
    if digest(plan) != PINS:
        raise ValueError("development commitments changed")
    pins = entries(plan)
    lock = ROOT / "source.sha256"
    if digest(lock) != pins[lock.name]:
        raise ValueError("wrong source manifest")
    for name, expected in entries(lock).items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"source mismatch for {name}")
    key = bytes.fromhex((HERE / "reveal.txt").read_text("ascii"))
    if len(key) != 32 or hashlib.sha256(key).hexdigest() != pins["key.bin"]:
        raise ValueError("reveal does not match development commitment")
    return pins, key


def check_result(doc, pins, exe, receipt):
    expected = {
        "phase": "dev",
        "domain": "overlap-dev-v1",
        "blocks": 256,
        "ticks_checked": 983040,
        "source_lock_sha256": pins["source.sha256"],
        "key_sha256": pins["key.bin"],
        "words_sha256": INPUT,
        "ticks_sha256": SCORES,
        "receipt_sha256": receipt,
    }
    if (
        any(doc[k] != v for k, v in expected.items())
        or doc["collection"]["executable_sha256"] != exe
    ):
        raise ValueError("wrong development replay")
    groups = doc["comparisons"]
    if {name: len(rows) for name, rows in groups.items()} != GROUPS:
        raise ValueError("incomplete comparison grid")
    passive = [v for v in doc["budget_decisions"] if v["access"] == "passive"]
    if (
        len(doc["budget_decisions"]) != 5
        or len(passive) != 1
        or passive[0]["reason"] != "development_ceiling"
        or passive[0]["development_blockers"] != ["I.T", "I.U"]
        or any(v["eligible"] for v in doc["budget_decisions"])
    ):
        raise ValueError("unexpected development decision")
    if (
        len(doc["ledger"]) != 41
        or len(doc["slices"]) != 45
        or len(doc["centers"]) != 16
    ):
        raise ValueError("incomplete summaries")


def verified(records, scratch, replay):
    pins, key = materials()
    receipt = digest(records / "run.json")
    if replay is None and receipt != RECEIPT:
        raise ValueError("wrong archived receipt")
    exe = pins["overlap"] if replay is None else digest(replay)
    path = scratch / "key.bin"
    path.write_bytes(key)
    # Use the unmodified reader, including its complete rational oracle and decision.
    result = subprocess.run(
        [
            sys.executable,
            "-BS",
            ROOT / "review.py",
            "dev",
            path,
            pins["key.bin"],
            exe,
            receipt,
            records,
        ],
        stdout=subprocess.PIPE,
        check=True,
    )
    doc = json.loads(result.stdout)
    check_result(doc, pins, exe, receipt)
    return doc


def fixed(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite statistic")
        return f"{value:.9f}"
    return value


def methods(doc):
    metrics = (
        "choose_a",
        "gross",
        "net",
        "regret",
        "hit",
        "severe",
        "gate",
        "avoidable",
        "gate_and_impulse",
        "gate_and_live_impulse",
        "tie_decisions",
        "tie_choices_a",
        "mean_reported_gap",
        "within_cell_variance",
    )
    costs = tuple(next(iter(doc["ledger"].values())))
    yield ("method", *metrics, *costs)
    for name, price in doc["ledger"].items():
        row = doc["slices"]["all"]["methods"][name]
        yield (name, *(row[k] for k in metrics), *(price[k] for k in costs))


def comparisons(doc):
    keys = (
        "candidate",
        "other",
        "wins",
        "losses",
        "worst_regression",
        "disagreement",
        "weighted_disagreement",
        "net_gain",
        "excess_severe",
        "excess_avoidable",
        "raw_gate_change",
    )
    yield ("group", *keys, "weighted_upper", "exclude_for_budget_ceiling")
    for group in GROUPS:
        for row in doc["comparisons"][group]:
            point = ""
            if group in ("passive", "active"):
                point = f"{row['weighted_upper']:.12f}"
                limit = Fraction(row["ceiling_exact"])
                if not limit <= Fraction(point) < limit + Fraction(1, 10**12):
                    raise ValueError("misrounded disagreement limit")
            yield (
                group,
                *(row[k] for k in keys),
                point,
                row.get("exclude_for_budget_ceiling"),
            )


def slices(doc):
    names = tuple(doc["ledger"])
    yield ("slice", "cells", "metric", *names)
    for tag, group in doc["slices"].items():
        if tag == "all":
            continue
        for metric in ("regret", "hit", "severe"):
            yield (
                tag,
                group["cells"],
                metric,
                *(f"{group['methods'][k][metric]:.7f}" for k in names),
            )


def centers(doc):
    yield (
        "direction",
        "tilt",
        "edge",
        "shock",
        "all_empirical_mse",
        "optimal_center_minus_shift",
        "minimum_variance",
        "mid_error_low",
        "mid_error_high",
        "mid_mse_minus_half",
        "mid_mse_zero",
        "mid_mse_plus_half",
    )
    for row in doc["centers"]:
        interval = row["mid_better_signed_e"]
        limits = ("", "") if interval is None else tuple(f"{v:.12f}" for v in interval)
        yield (
            *row["scene"],
            row["shock"],
            row["all_empirical_mse"],
            row["optimal_center_minus_shift"],
            row["minimum_variance"],
            *limits,
            *row["mid_theory_at_minus_half_zero_plus_half"],
        )


def timing(doc):
    clocks = doc["collection"]["timing"]
    yield ("design", "packets", "generation_ns_sum", "exposure_reduction_ns_sum")
    for design in clocks[0]["designs"]:
        times = [clock["designs"][design] for clock in clocks]
        yield (
            design,
            8 * sum(c["count"] for c in clocks),
            sum(t["generation_ns"] for t in times),
            sum(t["exposure_reduction_ns"] for t in times),
        )


def write_tables(doc, output):
    for name, table in zip(
        FILES, (methods, comparisons, slices, centers, timing), strict=True
    ):
        with (output / name).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerows(map(fixed, row) for row in table(doc))


def report(records, output, replay=None):
    records = records.resolve(strict=True)
    output = output.resolve()
    if records.is_relative_to(output) or output.is_relative_to(records):
        raise ValueError("separate the output and collection directories")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in FILES):
        raise FileExistsError("use a new table directory")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        data = verified(records, Path(tmp), replay)
    write_tables(data, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--replay-executable",
        type=Path,
        help="binary used for a new run, with its own clock records",
    )
    args = parser.parse_args()
    report(args.records, args.output, args.replay_executable)
