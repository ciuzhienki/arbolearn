"""Run as python3 -BS measure.py TEST_BIN NEW_DIR 10 from the source root."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path[:0] = [
    str(Path.cwd() / "crates/bench/compare/cubecl"),
    str(Path.cwd() / "device/bench"),
]
import gradient_clocks as clocks
from _isolated import accelerator
from _regression.paired import apply_holm, compare_blocks, summarize, valid_block

TEST = "_inference::prefix_probe::compare_captured_prefix"
PANELS = {"lake": (17, 16, 4), "cliff": (128, 48, 4), "residual": (17, 30, 7)}
PERIOD = 2_000_000
RULE = {"min_inside": 2, "max_gap_ns": 5 * PERIOD}


def checked(rows, samples, first):
    records = iter(rows)
    last = 0
    issues = (
        [] if samples and clocks.consistent_clock(samples) else ["missing_or_unstable"]
    )
    for model, (n, inputs, outputs) in PANELS.items():
        setup = None
        for i, active in enumerate((1, n // 2, n, n + 1)):
            reverse = first ^ (i % 2 == 1)
            for prefix in (reverse, not reverse):
                r = next(records)
                if setup is None:
                    setup = r["setup_ns"]
                required = {
                    "model": model,
                    "capacity": n,
                    "inputs": inputs,
                    "outputs": outputs,
                    "rows": active,
                    "prefix": prefix,
                    "setup_ns": setup,
                }
                if any(r[k] != v for k, v in required.items()):
                    raise ValueError("wrong workload or order")
                if (
                    r["warm_ns"] < 250_000_000
                    or r["warm_count"] < 3
                    or not valid_block(r["times_ns"], 301)
                ):
                    raise ValueError("missing warmup or timing")
                start, end = r["start_unix_ns"], r["end_unix_ns"]
                if start < last or end - start < sum(r["times_ns"]):
                    raise ValueError("invalid host timing")
                last = end
                r["clock"] = clocks.window(samples, r, RULE, issues.copy())
                yield r
    if next(records, None) is not None:
        raise ValueError("surplus blocks")


def summary(trials):
    cases = {}
    for run in trials:
        for row in run:
            name = f"{row['model']}/{row['rows']}"
            side = "prefix" if row["prefix"] else "dense"
            case = cases.setdefault(
                name, {"prefix": [], "dense": [], "clocks": [], "rows": row["rows"]}
            )
            case[side].append(row["times_ns"])
            case["clocks"].append(row["clock"])
    for name, x in cases.items():
        x["paired"] = compare_blocks(x["prefix"], x["dense"])
        for side in ("prefix", "dense"):
            stats = summarize(x[side], x["rows"])
            del stats["blocks_ns"]
            x[side] = stats
        print(name, *(round(m["median_ratio"], 4) for m in x["paired"].values()))
    regressions = apply_holm(cases)
    print("Holm regressions", regressions)
    return {"cases": cases, "regressions": regressions}


def main(binary, dest, pairs):
    if pairs < 2 or pairs % 2:
        raise ValueError("positive even number of paired processes required")
    dest.mkdir(parents=True)
    with binary.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    command = [
        str(binary.resolve()),
        "--ignored",
        "--nocapture",
        "--test-threads=1",
        "--exact",
        TEST,
    ]
    trials = []
    for i in range(pairs):
        first = bool(i % 2)
        extra = ["MCTS_PREFIX_FIRST=1"] if first else []
        rc, log, samples = clocks.capture(
            [
                "env",
                "-u",
                "MCTS_PREFIX_TRACE",
                "-u",
                "MCTS_PREFIX_MODEL",
                "-u",
                "MCTS_PREFIX_FIRST",
                "-u",
                "CUDA_LAUNCH_BLOCKING",
                *extra,
                *command,
            ],
            PERIOD,
        )
        if rc:
            raise RuntimeError(log[-2000:])
        rows = [
            json.loads(line.partition("prefix_timing ")[2])
            for line in log.splitlines()
            if "prefix_timing " in line
        ]
        rows = list(checked(rows, samples, first))
        record = {
            "program_sha256": sha,
            "accelerator": accelerator(0),
            "first_prefix": first,
            "results": rows,
            "clocks": samples,
            "period_ns": PERIOD,
            "clock_rule": RULE,
        }
        with gzip.open(dest / f"pair-{i + 1:02}.json.gz", "xt") as out:
            json.dump(record, out, separators=(",", ":"))
        trials.append(rows)
        print(
            "pair",
            i + 1,
            "clock windows",
            sum(r["clock"]["covered"] for r in rows),
            "/",
            len(rows),
            flush=True,
        )
    (dest / "summary.json").write_text(json.dumps(summary(trials)) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
