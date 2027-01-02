"""Verify guarded-page timings with the same control audit as the Lt experiments."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workspace"))
import check
import perf
import pool
from study import FIXED, IRREGULAR, ROOT, SMALL, STATIC, Experiment, Trial, digest


def spill(panel, seed, workload, jax=""):
    return Trial("guard-spill", panel, 10, seed, workload, jax, reference="score")


EXPERIMENT = Experiment(
    "pool",
    "spill",
    {
        "pool-guard-spill-score-standard": spill("standard", 341071, FIXED),
        "pool-guard-spill-score-single": spill("single", 341091, SMALL),
        "pool-guard-spill-score-irregular": spill("irregular", 341101, IRREGULAR),
        "pool-guard-spill-jax-standard": spill("standard", 341071, FIXED, STATIC),
    },
)


def tails(report, trial, rows):
    """Keep block contributions to each side's pooled P95 and request diagnostics."""
    for op in perf.OPS:
        case = trial[op]
        for label, side in (("spill", "rust"), ("peer", report["peer"])):
            field = f"{label}_{op}_"
            above = case[side]["pooled_p95"]["above_by_block"]
            for row, count, diag in zip(rows, above, case["diagnostics"], strict=True):
                row[field + "above_p95"] = count
                (threads,) = diag["blocks"][side]
                row[field + "runnable_ms"] = sum(t["runnable_ms"] for t in threads)
                row[field + "allocator_changed"] = (
                    None
                    if side == "jax"
                    else diag["before"][side]["allocator"]
                    != diag["after"][side]["allocator"]
                )


def check_programs(dest, quality):
    """Tie the timed binaries to the snapshot arms without the probe."""
    identities = {}
    for row in check.rows(dest, "memory"):
        arm = row["arm"]
        check.check(
            row, executable_sha256=identities.setdefault(arm, row["executable_sha256"])
        )
    workloads = {}
    for row in quality:
        key = row["panel"], row["task"]
        expected = {
            "program_sha256": identities[row["version"]],
            "workload_sha256": workloads.setdefault(key, row["workload_sha256"]),
        }
        if row["peer"] != "jax":
            expected["comparison_sha256"] = identities[row["peer"]]
        check.check(row, **expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", help="raw control reports")
    parser.add_argument(
        "--snapshots",
        type=Path,
        help="separate pool directory with source and executable manifests",
    )
    parser.add_argument(
        "--plan", action="store_true", help="print the effective measurement commands"
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--dest", type=Path, default=pool.DOCS)
    args = parser.parse_args()
    if args.plan:
        for name in EXPERIMENT.trials:
            print(perf.command(name, EXPERIMENT))
        return
    if args.folder:
        hashes, _ = pool.certificates(args.snapshots or args.folder)
        worker = digest(ROOT / "crates/bench/compare/training/control_jax.py")
        output = perf.comparisons(
            args.folder, EXPERIMENT, hashes, worker, extend_pairs=tails
        )
        check_programs(args.dest, output["quality.csv"])
        pool.publish(output, args.write, args.dest)
    elif args.write or args.snapshots:
        parser.error("raw reports required")
    check.verify_pairs(args.dest, EXPERIMENT)
    check_programs(args.dest, check.rows(args.dest, "quality"))


if __name__ == "__main__":
    main()
