"""Replay historical readers without changing the inputs or running collectors."""

import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

COMPARE = Path("bench/compare")
REPORT = Path("docs/performance")


def review(script, *args, rejection=False, cwd=None):
    print("Checking", script, *args, flush=True)
    # Some frozen readers import helpers from the former device crate path.
    result = subprocess.run(
        [sys.executable, "-BS", script, *args],
        cwd=cwd,
        env=dict(os.environ, PYTHONPATH=str(Path("crates/device/bench").resolve())),
        stdout=subprocess.PIPE,
        check=False,
    )
    if rejection:
        if result.returncode != 1 or json.loads(result.stdout)["ok"] is not False:
            raise ValueError(f"expected the recorded numerical failure in {script}")
    else:
        result.check_returncode()


def acceptance(source):
    """Regenerate the checkpoint comparisons without any precomputed choices."""
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for name in ("checksums.sha256", "protocol.md", "traj.csv"):
            shutil.copyfile(source / name, work / name)
        for script in source.glob("*.py"):
            shutil.copyfile(script, work / script.name)
        review("panel.py", "strip", "traj.csv", cwd=work)
        review("trial.py", cwd=work)
        review("panel.py", "score", "traj.csv", cwd=work)
        review("audit.py", cwd=work)
        subprocess.run(
            ["sha256sum", "--strict", "--check", "checksums.sha256"],
            cwd=work,
            check=True,
        )


def burn():
    cube = COMPARE / "cubecl"
    live = cube / "optimizer-state/live"
    layout = live / "layouts"
    published = live.parent / "published"
    report = REPORT / "burn"
    subprocess.run(
        [sys.executable, "-BS", "scripts/measurement/burn_tables.py", report],
        check=True,
    )
    data = report / "profiling/a16-live-groups"
    review(cube / "gradient-roots/single/summary.py")
    review(cube / "loader/reuse.py")
    review(layout / "controls.py", "summary", data / "layouts/controls")
    for name in ("profile", "shapes", "test_panel", "test_profile", "test_shapes"):
        review(layout / f"{name}.py")
    for name in ("alias", "baseline", "mapped", "precision", "resident", "rows"):
        review(layout / "report.py", "summary", data / f"layouts/{name}.json")
    review(live / "summary.py")
    review(published / "residency.py", "summary", data / "published/census.jsonl")
    for case in ("cliff", "joint", "pair"):
        review(
            published / "review.py",
            "summary",
            data / f"published/{case}.jsonl",
            rejection=case == "cliff",
        )
    review(cube / "pool/timing.py")
    review(cube / "pool/pool.py")
    for flags in ((), ("--wide",), ("--window",)):
        review(cube / "prediction-prefix/tables.py", *flags)
    review(cube / "workspace/check.py")
    for name in (
        "isolated/conditions/check",
        "isolated/conditions/test_check",
        "stability/stability",
        "stability/reach/check",
        "stability/replay/guard/report",
        "stability/replay/guard/scope/compare",
        "stability/replay/report",
    ):
        review(report / f"cpu/{name}.py")
    acceptance(report / "cpu/stability/acceptance")
    flow = report / "updates/continuous"
    review(flow / "residual/test_audit.py", "Archive")
    review(flow / "residual/test_export.py")
    for seed in ("47", "48", "53"):
        review(flow / "student/archive.py", seed)
    review(flow / "student/test_archive.py")


def learning(*, full=False):
    cube = COMPARE / "cubecl"
    timing = cube / "optimizer-state/published/labelled/timing"
    review(cube / "activation/test_native.py")
    review("scripts/measurement/publication.py")
    for mode in ("--window", "--bound"):
        review(timing / "review.py", mode, "--readme")
    review(timing / "jax/agreement.py", "--readme")
    supervised = COMPARE / "training/supervised"
    if not full:
        # The full reviewer separately compares these tables byte for byte.
        review(supervised / "alpha/review.py")
        review(supervised / "archive/test_archive.py")
        review(supervised / "quality/review.py", "--readme")
    for study in ("controls", "flex", "profiling"):
        review(supervised / study / "review.py")
    squared = supervised / "squared"
    review(squared / "pairs.py", "--readme", squared / "README.md")
    quality = COMPARE / "training/quality"
    refresh = quality / "refresh"
    decisions = refresh / "decisions"
    for path in (
        quality / "repeat",
        quality,
        quality / "targets",
        refresh / "confirm",
        refresh / "periods",
        refresh,
        decisions,
        decisions / "exchange",
        decisions / "system",
        decisions / "selection",
        decisions / "selection/single",
        decisions / "selection/size",
    ):
        review(path / "review.py")


def budget_summary(source: Path) -> str:
    first = {"pooled.csv": 8970, "support.csv": 8980}[source.name]
    expected = {
        (panel, task)
        for panel in (first, first + 1)
        for task in ("Lake", "Cliff", "Contracts")
    }
    counts = ["posthoc_missed_rows", "posthoc_affected_fits", "posthoc_falls_in_b"]
    result = io.StringIO()
    with source.open(newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        fields = [k for k in rows.fieldnames or () if k != "r_best_seed"]
        index = fields.index("posthoc_falls")
        fields[index : index + 1] = counts
        writer = csv.DictWriter(result, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            panel, task = int(row["panel"]), row["task"]
            if (panel, task) not in expected or row["n"] != "256":
                raise ValueError(f"invalid group in {source} at line {rows.line_num}")
            expected.remove((panel, task))
            row.pop("r_best_seed", None)
            events = row.pop("posthoc_falls").split()
            if bool(events) != (task == "Cliff"):
                raise ValueError(f"unexpected cliff coverage for {panel} {task}")
            missed = set()
            falls = 0
            for event in events:
                seed, state, action, count = map(int, event.split("/"))
                key = seed, state, action
                if not 0 <= seed - panel * 1000 < 256 or key in missed:
                    raise ValueError(f"unexpected or duplicate row for {panel}")
                if not 1 <= count <= 16:
                    raise ValueError(f"invalid fall count for {panel}")
                missed.add(key)
                falls += count
            if missed:
                fits = len({seed for seed, _, _ in missed})
                row.update(zip(counts, (len(missed), fits, falls), strict=True))
            writer.writerow(row)
    if expected:
        raise ValueError(f"missing groups in {source}")
    return result.getvalue()


def budget():
    report = REPORT / "budget"
    data = report / "data"
    for study in ("pooled", "support"):
        summary = data / f"{study}-summary.csv"
        if budget_summary(data / f"{study}.csv") != summary.read_text():
            raise ValueError(f"budget summary changed: {summary}")
    root = COMPARE / "budget"
    review(root / "acquisition/report.py", report / "acquisition")
    for name, first, second in (
        ("action_cross", "action-cross-cases", "action-cross-states"),
        ("exit", "exit-cases", "exit-costs"),
        ("slot_cross", "slot-cross-cases", "support-cases"),
    ):
        review(root / f"{name}.py", data / f"{first}.csv", data / f"{second}.csv")
    review(root / "ppo/report.py")
    review(root / "ppo/test_horizons.py")
    plans = root / "return_plan"
    rows = REPORT / "returns/search-plan"
    review("-m", "unittest", "discover", "-s", plans / "lookup", "-p", "test_check.py")
    review(plans / "lookup/check.py", rows / "lookup")
    review(plans / "check.py", rows)
    review(plans / "dynamics.py", rows)
    for reader, table in (
        ("cap/review", "cap"),
        ("cross/audit", "cross"),
        ("effects", "changes"),
        ("readout/response", "readout/response"),
        ("readout/review", "readout"),
    ):
        review(plans / f"{reader}.py", rows, rows / table)
    for name in (
        "compact/run",
        "retained/run",
        "sweeps/partial/binary",
        "sweeps/partial/omit/exact",
        "sweeps/regression/run",
    ):
        review(COMPARE / f"settled/{name}.py")
    for name in ("timing", "timing/first"):
        review(
            COMPARE / "settled/sweeps/timing/report.py",
            report / "settled/sweeps" / name,
        )
    for name in (
        "menus/means/check",
        "menus/means/streams/check",
        "menus/means/test_means",
        "policy-menu/check",
    ):
        review(report / f"{name}.py")


def classification():
    """Check all comparison groups before computing the published timing ratios."""
    groups = defaultdict(list)
    for name in ("classification.csv", "classification-pairs.csv"):
        with (REPORT / "returns" / name).open(newline="") as source:
            for row in csv.DictReader(source):
                fields = (
                    "platform",
                    "condition",
                    "phase",
                    "libs",
                    "steps",
                    "lanes",
                    "case",
                )
                key = (row.get("candidate", "cached_edges"), *(row[k] for k in fields))
                groups[key].append(row)
    if len(groups) != 989:
        raise ValueError(f"expected 989 classification groups, got {len(groups)}")
    for key, rows in groups.items():
        fresh = 8 if key[0] == "slices" else 6
        if len(rows) != {"fresh": fresh, "repeat": 8}.get(key[3], 1):
            raise ValueError(f"unbalanced timing groups for {key}")
        for suffix in ("_ms", "_p95_ms"):
            pairs = [
                (float(r["before" + suffix]), float(r["after" + suffix])) for r in rows
            ]
            if key[4] == "BA":
                pairs = [(y, x) for x, y in pairs]
            ratio = median(y / x for x, y in pairs)
            if not (math.isfinite(ratio) and ratio > 0):
                raise ValueError(f"invalid time ratio for {key}")
    print("Recomputed both median ratios in 989 classification groups")


def serial():
    # Compare the two CSV outputs in memory. The original driver overwrites them.
    sys.path[:0] = [
        "crates/device/bench",
        "bench/compare/cpu/search",
        "docs/performance/regression/cpu-search/serial",
    ]
    import replay

    outputs = set()

    def compare(name, rows):
        data = io.StringIO()
        writer = csv.DictWriter(data, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if (replay.ROOT / name).read_bytes() != data.getvalue().encode():
            raise ValueError(f"serial replay changed {name}")
        outputs.add(name)

    replay.write = compare
    replay.main()
    if outputs != {"resources.csv", "results.csv"}:
        raise ValueError(f"unexpected serial replay files {outputs}")


def regression():
    for name in (
        "report",
        "screen/test_batch",
        "screen/test_screen",
        "screen/test_width",
        "test_replay",
    ):
        review(COMPARE / f"learning/replay/{name}.py")
    review(REPORT / "learning/braking/report.py")
    review(REPORT / "learning/braking/test_braking.py")
    report = REPORT / "regression"
    data = report / "allocation"
    review(report / "affine-check.py")
    for name in ("amd-compact", "amd-native", "amd", "pairs"):
        review(report / "affine-check.py", "--csv", data / f"{name}.csv")
    for name in ("builds/amd-fma", "projections/amd58", "projections/amd61"):
        review(data / "builds/multi.py", "--csv", data / f"{name}-multi.csv")
    review(data / "builds/replay.py")
    review(data / "builds/replay.py", "--projections")
    review(data / "masks/replay.py")
    review(report / "cpu-search/check.py")
    review(report / "cpu-search/unvisited/replay.py")
    review(report / "tilt.py")
    classification()
    serial()


if __name__ == "__main__":
    if not __debug__ or os.environ.get("ARBOLEARN_REVIEW_TREE") != str(Path.cwd()):
        sys.exit("Run scripts/test/review from the checkout or extracted study package")
    if sys.argv[1:] == ["burn"]:
        burn()
    elif sys.argv[1:] == ["learning"]:
        learning()
    elif len(sys.argv) == 1:
        burn()
        learning(full=True)
        budget()
        regression()
    else:
        sys.exit("Unknown panel family")
