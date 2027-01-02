"""Verify A16 shape comparisons or regenerate them from the three paired reports."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import controls
import fits
from controls import MEMORY, OPS, check, number, require, table
from shape_rows import (
    CALLS,
    DEFAULT,
    ORDER,
    SIDES,
    TASKS,
    TRIALS,
    N,
    extract,
    first,
    load,
)


def header(meta):
    h = meta["header"]
    require(
        h["program_sha256"] == meta["sha256"]["prefix"]
        and h["jax_worker_sha256"] == meta["sha256"]["control_jax.py"],
        "worker identity",
    )
    require(set(meta["reports"]) == set(TRIALS), "report coverage")
    expected = {
        "workers": 2,
        "machine": "x86_64",
        "accelerator": ["NVIDIA A16, 580.178.04"],
        "timing_scope": "fresh_pairs",
        "isolated_workers": True,
        "pair_unit": "process",
        "order_seed": ORDER,
        "blocks": N,
        "first_operation": "train",
        "warmup_ms": 220,
        "warmup": 5,
        "warmup_source": "self",
        "precondition_with_training": True,
        "calls_per_block": CALLS,
        "diagnostics_enabled": True,
        "check_repeats": True,
        "check_trace": True,
        "max_clock_spread": None,
        "max_runnable_share": None,
        "peer": "jax",
        "gates": {"timing": True, "policy": False},
    }
    require(all(h[k] == v for k, v in expected.items()), "control settings")
    require(
        meta["build"]["debug_assertions"] is False
        and meta["build"]["checked_gradients"] is True,
        "build",
    )


def paired(rows, result, pooled, op, metric):
    """Reproduce sign intervals directly for n=12. One family per layout."""

    def ratio(i, name):
        a, b = (number(rows[side][i], f"{op}_{name}_ns") for side in SIDES)
        require(min(a, b) > 0, "invalid timing")
        return a / b

    points = sorted(ratio(i, metric) for i in range(N))
    omit = [ratio(i, "omit_" + metric) for i in range(N)]
    # Binomial tails at ranks 0, 1, 2 and 3 are 1, 13, 79, and 299 over 4096.
    # The two-sided 95% interval trims 2 per side, the 12-test family trims 0.
    check(
        result,
        paired_ratio=median(points),
        family_low=points[0],
        family_high=points[-1],
        drop_one_low=min(omit),
        drop_one_high=max(omit),
        pooled_ratio=pooled[0] / pooled[1],
    )
    worse = sum(x > 1 for x in points)
    return sum(math.comb(N, j) for j in range(worse, N + 1)) / 2**N, points


def trace(row, obs, op):
    def val(field):
        return number(obs, op + "_" + field)

    require(0 <= val("retained_q") <= number(row, "max_abs_q") + 1e-12, "Q check")
    for k in ("mean", "start", "q_rmse"):
        check(row, **{k + "_delta": table.cell(val("rust_" + k) - val("jax_" + k))})
    keys = ["rust_repeat_loss", "jax_repeat_loss"]
    if op == "train":
        keys += ["retained_loss", "online", "target", "first_loss", "last_loss"]
        check(row, max_abs_weight=table.cell(max(val("online"), val("target"))))
        for k in ("retained_loss", "first_loss", "last_loss"):
            require(val(k) <= number(row, "max_abs_loss") + 1e-12, "loss check")
    gaps = [number(row, k) for k in ("rust_repeat_dq", "peer_repeat_dq", "max_abs_q")]
    require(
        all(0 <= d <= 5e-6 for d in gaps + [val(k) for k in keys]),
        "gap exceeds absolute tolerance",
    )


def workers(rows, obs, fields):
    for s in SIDES:
        require(len(rows[s]) == N, "worker coverage")
        for i, r in enumerate(rows[s]):
            check(r, pair=i, first=first(i), side=s)
            require(number(r, "setup_ns") > 0, "setup time")
            for op in OPS:
                check(r, **{f"{op}_before": 1755, f"{op}_after": 1755})

                def value(k, r=r, op=op):
                    return number(r, op + "_" + k)

                require(
                    value("warm_ns") > value("first_ns") > 0
                    and value("extra_ns") >= 220_000_000
                    and value("calls") > 0,
                    "warmup budget",
                )
                require(
                    value("total_ns") > value("p95_ns") >= value("median_ns") > 0
                    and 0 <= value("wait") <= 1,
                    "observation",
                )
        ready = median(int(r["setup_ns"]) + int(r["train_first_ns"]) for r in rows[s])
        check(obs, **{s + "_ready_ns": ready})
    for metric, record in fields.items():
        a, b = ([number(r, metric) for r in rows[s]] for s in SIDES)
        require(min(a + b) >= 0, "memory")
        ratio = (
            median(x / y for x, y in zip(a, b, strict=True)) if min(a + b) > 0 else None
        )
        check(
            record,
            rust_max_mib=table.cell(max(a)),
            peer_max_mib=table.cell(max(b)),
            paired_ratio=table.cell(ratio) if ratio is not None else "",
        )


def times(rows, row, obs, name, op):
    seed, batch, hidden, steps, width, _ = TRIALS[name]
    check(
        row,
        seed=seed,
        batch=batch,
        hidden=hidden,
        steps=steps,
        blocks=N,
        repeat=CALLS[op],
        candidate="prefix",
        reference="jax",
        method="double",
        replay=obs["replay"][:12],
        first_op="train",
        warmup=5,
        warmup_ms=220,
    )
    if op == "train":
        check(
            row,
            mode="rolling",
            boundary=f"group({width}) deferred",
            transfer_model=False,
            static=False,
            compact=False,
            jax_unroll=4,
            powi=True,
            jax_controls=True,
        )
    else:
        check(row, mode="graph")
    for side, nick in SIDES.items():
        samples = rows[side]

        def values(key, samples=samples):
            return [number(r, key) for r in samples]

        wait = values(op + "_wait")
        setup = median(values("setup_ns")) / 1e6
        cost = median(values(op + "_first_ns")) / 1e6
        measures = {
            "setup_ms": setup,
            "first_ms": cost,
            "runnable_median": median(wait),
            "runnable_max": max(wait),
        }
        check(row, **{nick + "_" + k: table.cell(v) for k, v in measures.items()})
    trace(row, obs, op)


def verify(meta, files):
    header(meta)
    controls.validate(files)
    require(
        {k: len(v) for k, v in files.items()}
        == {"timings": 18, "evidence": 36, "memory": 45, "processes": 216, "checks": 9},
        "coverage",
    )

    def index(name, *keys):
        result = {tuple(r[k] for k in ("trial", "task", *keys)): r for r in files[name]}
        require(len(result) == len(files[name]), f"duplicate {name}")
        return result

    processes = index("processes", "side", "pair")
    checks = index("checks")
    records = index("timings", "op")
    evidence = index("evidence", "op", "metric")
    counters = index("memory", "metric")
    for name in TRIALS:
        family = []
        for task in TASKS:
            obs = checks[name, task]
            rows = {
                s: [processes[name, task, s, str(i)] for i in range(N)] for s in SIDES
            }
            workers(rows, obs, {m: counters[name, task, m] for m in MEMORY})
            for op in OPS:
                row = records[name, task, op]
                times(rows, row, obs, name, op)
                check(
                    row,
                    program=meta["header"]["program_sha256"][:12],
                    worker=meta["header"]["jax_worker_sha256"][:12],
                    comparison=meta["packages"]["jax"],
                )
                for metric in ("median", "p95"):
                    result = evidence[name, task, op, metric]
                    pooled = [number(obs, f"{op}_{s}_{metric}_ns") for s in SIDES]
                    p, points = paired(rows, result, pooled, op, metric)
                    check(
                        row,
                        **{
                            metric + "_low": table.cell(points[2]),
                            metric + "_high": table.cell(points[-3]),
                            "rust_" + metric + "_us": table.cell(pooled[0] / 1e3),
                            "peer_" + metric + "_us": table.cell(pooled[1] / 1e3),
                        },
                    )
                    family.append((p, result))
        adjusted = 0.0
        for i, (p, result) in enumerate(sorted(family, key=lambda x: x[0])):
            adjusted = min(1.0, max(adjusted, p * (12 - i)))
            check(result, legacy_holm=adjusted)
    return files


def summary(data):
    for r in data["timings"]:
        print(r["trial"], r["task"], r["op"], r["median_ratio"], r["p95_ratio"])
    for side in SIDES:
        starts = [r for r in data["processes"] if r["side"] == side]

        def seconds(k, starts=starts):
            return round(sum(int(r[k]) for r in starts) / 1e9, 4)

        print(side, "setup seconds", seconds("setup_ns"))
        for op in OPS:
            print(
                op,
                "warm / conditioning / timed seconds",
                *(seconds(f"{op}_{k}_ns") for k in ("warm", "extra", "total")),
            )
    print("Within 5%", sum(r["status"] == "within" for r in data["evidence"]), "/ 36")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=DEFAULT)
    cli.add_argument(
        "--source",
        type=Path,
        help="audit raw shapes/*.json, prefix.sha256 and versions.txt",
    )
    cli.add_argument(
        "--save", action="store_true", help="create a new archive from --source"
    )
    cli.add_argument(
        "--commands",
        nargs=2,
        type=Path,
        metavar=("BIN", "OUT"),
        help="print rerun commands",
    )
    args = cli.parse_args()
    if args.save and not args.source:
        cli.error("--save needs --source")
    meta, data = extract(args.source) if args.source else load(args.archive)
    verify(meta, data)
    if args.save:
        controls.write(args.archive, data)
        with (args.archive / "manifest.json").open("x") as out:
            json.dump(meta, out, indent=2, allow_nan=False)
            out.write("\n")
    if args.source:
        require(load(args.archive) == (meta, data), "raw reports differ from archive")
    if args.commands:
        for name, shape in TRIALS.items():
            rows = [r for r in data["timings"] if r["trial"] == name]
            settings = {
                "order_seed": str(ORDER),
                "sync": str(shape[-1]),
                "precondition_with_training": "True",
            }
            print(fits.command(rows, settings, *args.commands))
    else:
        summary(data)


if __name__ == "__main__":
    main()
