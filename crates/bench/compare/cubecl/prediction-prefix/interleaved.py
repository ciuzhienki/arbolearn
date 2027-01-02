"""Time the same graph in balanced orders, using one process per matched observation."""

import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import NamedTuple

from measure import (
    PERIOD,
    RULE,
    TEST,
    accelerator,
    apply_holm,
    clocks,
    compare_blocks,
    summarize,
    valid_block,
)


class Study(NamedTuple):
    panels: dict[str, tuple[int, int, int, tuple[int, ...]]]
    arms: tuple[str, ...]
    order: tuple[str, ...]
    comparisons: tuple[tuple[str, str], ...]
    warm_ns: int
    calls: int

    def schedule(self, shift):
        for model, (capacity, inputs, outputs, requests) in self.panels.items():
            tags = {
                "model": model,
                "capacity": capacity,
                "inputs": inputs,
                "outputs": outputs,
            }
            for i, rows in enumerate(requests):
                for r in range(len(self.order)):
                    for index in self.order[(shift + i + r) % len(self.order)]:
                        yield dict(tags, rows=rows, round=r, arm=self.arms[int(index)])

    def checked(self, rows, samples, shift):
        setup = {}
        previous = 0
        issues = (
            []
            if samples and clocks.consistent_clock(samples)
            else ["missing_or_unstable"]
        )
        for row, tags in zip(rows, self.schedule(shift), strict=True):
            if any(type(row[k]) is not type(v) or row[k] != v for k, v in tags.items()):
                raise ValueError("unexpected panel, order or arm")
            initial = row["setup_ns"]
            if not (0 < initial == setup.setdefault(row["model"], initial)):
                raise ValueError("inconsistent capture duration")
            if (
                row["warm_ns"] < self.warm_ns
                or row["warm_count"] < 3
                or not valid_block(row["times_ns"], self.calls)
            ):
                raise ValueError("missing warmup or timing")
            start, end = row["start_unix_ns"], row["end_unix_ns"]
            if start < previous or end - start < sum(row["times_ns"]):
                raise ValueError("overlapping or invalid host intervals")
            previous = end
            row["clock"] = clocks.window(samples, row, RULE, issues.copy())
            yield row

    def summary(self, trials):
        # All rounds share a CUDA graph. Count each process once.
        blocks = {}
        for i, trial in enumerate(trials):
            for row in trial:
                key = f"{row['model']}/{row['rows']}"
                case = blocks.setdefault(key, {})
                values = case.setdefault(row["arm"], [])
                if row["round"] == 0:
                    values.append([])
                values[i].extend(row["times_ns"])
        cases, tests = {}, {}
        for name, arms in blocks.items():
            units = int(name.split("/")[1])
            result = {}
            for arm in self.arms:
                if not all(
                    valid_block(samples, self.calls * len(self.order))
                    for samples in arms[arm]
                ):
                    raise ValueError("incomplete rounds")
                data = summarize(arms[arm], units)
                result[arm] = {
                    k: data[k] for k in ("median_us", "p95_us", "per_second")
                }
            for left, right in self.comparisons:
                ratio = f"{left}/{right}"
                comparison = compare_blocks(arms[left], arms[right])
                result[ratio] = comparison
                tests[f"{name}/{ratio}"] = {"paired": comparison}
            print(
                name,
                *(
                    round(result[f"{a}/{b}"]["median"]["median_ratio"], 4)
                    for a, b in self.comparisons
                ),
            )
            cases[name] = result
        regressions = apply_holm(tests)
        print("Holm regressions", regressions)
        return {"cases": cases, "regressions": regressions}

    def main(self, binary, dest, count=12):
        if count < len(self.order) or count % len(self.order):
            raise ValueError(f"use a positive multiple of {len(self.order)} processes")
        dest.mkdir(parents=True)
        with binary.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        trials = []
        for i in range(count):
            shift = i % len(self.order)
            code, log, samples = clocks.capture(
                [
                    "env",
                    "-u",
                    "MCTS_PREFIX_TRACE",
                    "-u",
                    "MCTS_PREFIX_MODEL",
                    "-u",
                    "CUDA_LAUNCH_BLOCKING",
                    f"MCTS_PREFIX_ROTATE={shift}",
                    str(binary.resolve()),
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                    "--exact",
                    TEST,
                ],
                PERIOD,
            )
            if code:
                raise RuntimeError(log[-2000:])
            rows = [
                json.loads(s.split("prefix_timing ", 1)[1])
                for s in log.splitlines()
                if "prefix_timing " in s
            ]
            rows = list(self.checked(rows, samples, shift))
            record = {
                "program_sha256": digest,
                "accelerator": accelerator(0),
                "rotation": shift,
                "results": rows,
                "clocks": samples,
                "period_ns": PERIOD,
                "clock_rule": RULE,
            }
            with gzip.open(
                dest / f"pair-{i + 1:02}.json.gz", "xt", compresslevel=3
            ) as f:
                json.dump(record, f, separators=(",", ":"))
            trials.append(rows)
            print(
                "process",
                i + 1,
                "clock windows",
                sum(r["clock"]["covered"] for r in rows),
                "/",
                len(rows),
                flush=True,
            )
        (dest / "summary.json").write_text(json.dumps(self.summary(trials)) + "\n")

    def run(self):
        self.main(Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:]))
