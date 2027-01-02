"""Audit paired conclusions and memory summaries using only the published CSVs."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

import perf
from export import PHASES
from study import ARMS, DOCS, MEMORY, MEMORY_ARMS, QMEM, ROOT, STANDARD, TASKS

sys.path.insert(0, str(ROOT / "crates/device/bench"))
from _regression.paired import apply_holm, interval, sign_probability


def check(row, **fields):
    for key, value in fields.items():
        expected = "" if value is None else str(value)
        if row[key] != expected:
            name = row.get("report", row.get("case"))
            raise ValueError(f"{name} {key} has {row[key]}, expected {expected}")


def verify_timing(run, cfg, pairs, quality, timing, experiment=QMEM):
    name = run["report"]
    check(
        run,
        version=cfg.version,
        panel=cfg.panel,
        peer=cfg.peer,
        order_seed=cfg.order_seed,
        pairs_per_task=cfg.blocks,
        command=perf.command(name, experiment),
    )
    args = perf.options(perf.arguments(name, experiment=experiment))
    family = {}
    for task in TASKS:
        group = [next(pairs) for _ in range(cfg.blocks)]
        summary = next(quality)
        identity = {k: run[k] for k in ("report", "version", "panel", "peer")}
        identity.update(
            perf.metadata(perf.settings(args, task, args.method[0], args.seed[0]))
        )
        check(summary, **identity, pairs=cfg.blocks)
        for i, reverse in enumerate(perf.pair_order(cfg.blocks, cfg.order_seed)):
            check(
                group[i],
                **identity,
                pair=i + 1,
                first="peer" if reverse else experiment.prefix,
            )
        for side in (experiment.prefix, "peer"):
            ready = median(int(row[side + "_ready_ns"]) for row in group) / 1e6
            if float(summary[side + "_ready_ms"]) != ready:
                raise ValueError(f"{name}/{task} ready time differs")
            for field in ("_peak_mib", "_gpu_resident_mib"):
                if float(summary[side + field]) != max(
                    float(r[side + field]) for r in group
                ):
                    raise ValueError(f"{name}/{task} memory maximum differs")
        for op in perf.OPS:
            row = next(timing)
            check(row, **identity, op=op, pairs=cfg.blocks)
            changed = sum(int(r[op + "_disagreements"]) > 0 for r in group)
            check(summary, **{op + "_disagreement_pairs": changed})
            family[task, op] = {"paired": {}, "row": row}
            for metric in ("median", "p95"):
                field = f"_{op}_{metric}_ns"
                ratios = [
                    int(r[experiment.prefix + field]) / int(r["peer" + field])
                    for r in group
                ]
                slower = sum(x > 1 for x in ratios)
                low, high = interval(ratios)
                check(
                    row,
                    **{
                        metric + "_ratio": median(ratios),
                        metric + "_slower_pairs": slower,
                        metric + "_low": low,
                        metric + "_high": high,
                    },
                )
                family[task, op]["paired"][metric] = {
                    "ratios": ratios,
                    "p": sign_probability(slower, len(ratios)),
                }
    failures = apply_holm(family)
    for obs in family.values():
        for metric, values in obs["paired"].items():
            low, high = values["family_interval"] or (None, None)
            check(
                obs["row"],
                **{
                    metric + "_family_low": low,
                    metric + "_family_high": high,
                    metric + "_holm_p": values["holm_p"],
                    metric + "_regression": values["regression"],
                },
            )
    print(name, len(failures), "Holm regressions")


def rows(folder, name):
    with (folder / (name + ".csv")).open() as stream:
        return iter(list(csv.DictReader(stream)))


def verify_pairs(folder, experiment=QMEM):
    runs, pairs, quality, timing = tables = [
        rows(folder, name) for name in ("runs", "pairs", "quality", "timing")
    ]
    for name, cfg in experiment.trials.items():
        run = next(runs)
        check(run, report=name)
        verify_timing(run, cfg, pairs, quality, timing, experiment)
    if any(next(table, None) is not None for table in tables):
        raise ValueError("unexpected timing rows")


def verify(folder):
    verify_pairs(folder)
    summary, stages = tables = [rows(folder, name) for name in ("summary", "stages")]
    for case, changes in MEMORY.items():
        for arm in MEMORY_ARMS:
            row = next(summary)
            check(row, case=case, variant=ARMS[arm])
            if json.loads(row["spec"]) != STANDARD | changes:
                raise ValueError(f"{case} memory spec differs")
            for phase in PHASES:
                snap = next(stages)
                check(snap, case=case, variant=ARMS[arm], phase=phase)
                if phase in ("repeated", "retained"):
                    for metric in (
                        "live_bytes",
                        "reserved_bytes",
                        "device_delta_bytes",
                    ):
                        check(row, **{phase + "_" + metric: snap[metric]})
    if any(next(table, None) is not None for table in tables):
        raise ValueError("unexpected rows")
    print("Published memory summaries and paired statistics agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DOCS)
    verify(parser.parse_args().dest)
