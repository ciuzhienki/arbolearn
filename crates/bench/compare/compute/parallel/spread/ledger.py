"""Validate every record against the schedule and the measured launch geometry."""

import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from record import SECTIONS, schedule
from slate import CALLS, HEADER, digest, require


class Sample(NamedTuple):
    ns: int
    calls: int
    rows: int
    sm: int
    grid: int
    threads: int
    words: int
    checksum: str
    retained: int
    visits: int
    expansions: int


def number(s):
    require(s.isascii() and s.isdecimal() and str(int(s)) == s, f"bad integer {s!r}")
    return int(s)


def ceil(n, d):
    return (n + d - 1) // d


def check(sample, job, task, arm):
    n, _a, b, _, pattern = job.shape
    short = pattern == "one"
    visits = 17400 if pattern in ("piles", "shuffle") else n * b
    name = f"{job.name}/{task}/{arm}"
    require(
        sample.ns > 0
        and sample.words > 0
        and re.fullmatch("[0-9a-f]{16}", sample.checksum),
        f"bad output {name}",
    )
    require(
        sample.visits == visits and n <= sample.expansions <= visits, f"work {name}"
    )
    require((sample.retained == 0) == short, f"missing retained tree {name}")
    if pattern in ("piles", "shuffle"):
        require(
            sample.expansions == 9861 and sample.retained == 1815840,
            f"pile work {name}",
        )
    calls = 1 if short else CALLS[task]
    require(calls == sample.calls, f"calls {name}")
    if calls:
        sm = sample.sm
        require(sm > 0 and sample.rows == n, f"hardware or size {name}")
        old = arm in (63, 64)
        span = 64 if old else arm or min(32, ceil(n, 2 * sm))
        require(
            sample.grid == ceil(n, span) and sample.threads == (64 if old else 32),
            f"grid {name}",
        )
    else:
        require(not any(sample[2:6]), f"unexpected launch {name}")


def lengths(job, outputs):
    n, a, *_ = job.shape
    planes = 8 + 5 * n + 4 * n * a
    labels = 4 + n * (a + 2)
    query = 1 + 8 * n
    want = {
        "play": n + 1,
        "planes": planes,
        "after": planes,
        "value": n + 1,
        "labels": labels,
        "fresh": labels,
        "empirical": labels,
        "query": query,
        "recover": labels + 2,
    }
    if "rank" in outputs:
        rank = outputs["rank"].words
        extra = rank - 1 - 3 * n
        require(
            15 * n <= extra <= 15 * min(n * a, outputs["rank"].visits)
            and extra % 15 == 0,
            f"rank {job.name}",
        )
        want["cross"] = planes + n + 4 * n * a + rank + query + labels
    for task, out in outputs.items():
        require(want.get(task, out.words) == out.words, f"word count {job.name}/{task}")
    for left, right in [("labels", "fresh"), ("planes", "after")]:
        if left in outputs and right in outputs:
            require(
                outputs[left].checksum == outputs[right].checksum,
                f"changed read {job.name}",
            )


def parse(text, jobs):
    rows = csv.reader(io.StringIO(text), delimiter="\t", strict=True)
    require(next(rows, None) == HEADER, "bad header")
    data = {}
    sms = set()
    for job in jobs:
        require(job.name not in data, f"repeated case {job.name}")
        observed = data[job.name] = {}
        first = {}
        cost = None
        for task in job.tasks():
            group = observed[task] = defaultdict(list)
            for i, arm in enumerate(job.arms):
                fields = next(rows, [])
                require(
                    len(fields) == len(HEADER)
                    and fields[:4] == [job.name, task, str(i), str(arm)],
                    f"missing or reordered record {job.name}/{task}/{i}",
                )
                sample = Sample(
                    *map(number, fields[4:11]), fields[11], *map(number, fields[12:])
                )
                check(sample, job, task, arm)
                if sample.calls:
                    sms.add(sample.sm)
                if cost is None:
                    cost = sample[-3:]
                require(cost == sample[-3:], f"changed work {job.name}")
                if task not in first:
                    first[task] = sample
                require(
                    first[task][6:] == sample[6:], f"changed output {job.name}/{task}"
                )
                group[arm].append(sample)
        lengths(job, first)
    require(len(sms) == 1 and not list(rows), "changed device or extra observations")
    return data


def trace_table(text):
    wanted = {"::steps::search", "::search::labels", "::pass::update"}
    seen = {}
    for line in text.splitlines():
        identity, address, x, y, z, checksum = line.split("\t")
        require(
            identity not in seen and re.fullmatch("[0-9a-f]{64}", checksum),
            "recompiled same kernel",
        )
        require(address == "U32", f"unexpected address type {identity}")
        seen[identity] = (int(x), int(y), int(z))
    for short in wanted:
        for old in (False, True):
            key = short if not old else "::previous_".join(short.rsplit("::", 1))
            dims = [d for i, d in seen.items() if key + "::" in i]
            require(
                dims == [(32, 2 if old else 1, 1)],
                f"missing or incorrect specialization {key}",
            )
    return seen


def stable(data):
    return [
        (name, task, arm, [s[1:] for s in runs])
        for name, tasks in data.items()
        for task, samples in tasks.items()
        for arm, runs in samples.items()
    ]


def same_precision(data):
    # Every cold pair and every tracing pair used the same table and inputs.
    for name, tasks in data.items():
        if name.startswith("trace0-"):
            other = name.replace("trace0-", "trace64-")
        elif name.startswith("first") and name.endswith("-0"):
            other = name[:-1] + "64"
        else:
            continue
        for task, values in tasks.items():
            require(
                values[0][0][6:] == data[other][task][64][0][6:],
                f"cold mismatch {name}",
            )


def load_section(records, section, keys):
    groups = list(schedule(keys, section))
    jobs = [j for group in groups for j in group]
    path = Path(records) / section
    meta = json.loads((path / "machine.json").read_text())
    expected = digest("".join(j.line() for j in jobs).encode())
    elapsed = meta.pop("elapsed_ns")
    require(
        meta.pop("section") == section and meta.pop("jobs") == expected, "wrong jobs"
    )
    require(
        len(elapsed) == len(groups) and all(t > 0 for t in elapsed), "process counts"
    )
    data = parse((path / "observations.tsv").read_text(), jobs)
    same_precision(data)
    if section == "trace":
        trace_table((path / "kernels.tsv").read_text())
    return data, meta, elapsed


def load(records, keys):
    data = {}
    timings = {}
    machine = None
    for section in SECTIONS:
        data[section], meta, timings[section] = load_section(records, section, keys)
        if machine is None:
            machine = meta
        require(machine == meta, "changed setup")
    return data, machine, timings
