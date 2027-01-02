"""Frozen per-panel accounting, paired timing tests, and descriptive error checks."""

import json
import math
import random
import statistics as st

from experiment import HERE, PANELS, WEIGHT, WORK, check, keyset, schedule, sha
from receipts import MODES, measured, validate

GATES = (
    ("online", "Teacher", "Dense", 0.85),
    ("online", "Direct", "Full", 0.85),
    ("online", "Teacher", "Growing", 1.15),
    ("online", "Direct", "Linear", 1.15),
    ("lookup", "Direct", "Previous", 0.90),
    ("loose", "Direct", "Linear", 0.50),
)


def read(records):
    heads = {}
    jobs = []
    for name in PANELS:
        path = records / f"{name}.jsonl"
        first, *lines = path.read_text(encoding="ascii").splitlines()
        header = json.loads(first)
        check(header["panel"] == name and header["stations"] == WEIGHT, "inputs")
        meta = header["host"]
        check(meta["sources"] == sha(HERE / "sources.sha256"), "wrong source inventory")
        check(meta["pinned_cpus"] == 1, "unbound timing")
        if name == PANELS[-1]:
            check(meta == heads[PANELS[1]]["host"], "test run changed")
        heads[name] = header
        for line in lines:
            job = json.loads(line)
            check(job["job"][0] == name, "mixed files")
            jobs.append(job)
    blocks = validate(jobs, list(schedule(keyset())))
    return heads, jobs, blocks


def sign(wins):
    tail = sum(math.comb(24, k) for k in range(wins, 25))
    return min(1.0, 12 * tail / (1 << 24))


def timing(data, num, den, threshold):
    """Ratios of opposing sums. Input counts match within a block."""
    pairs = [(r[num]["time"], r[den]["time"]) for r in data]
    check(len(pairs) == 24, "timing block count")
    ratios = [a / b for a, b in pairs]
    ordered = sorted(ratios)
    lo, hi = ordered[4], ordered[19]
    wins = sum(a * 100 < b * round(threshold * 100) for a, b in pairs)
    worst = max(ratios)
    return (
        threshold,
        wins,
        sign(wins),
        int(sign(wins) <= 0.05),
        st.median(ratios),
        lo,
        hi,
        sum(x for x, _ in pairs) / sum(y for _, y in pairs),
        worst,
        ratios.index(worst),
    )


def errors(data, num, den):
    def mse(name):
        return [r[name]["loss"] / r[name]["n"] for r in data]

    a, b = mse(num), mse(den)
    check(len(a) == len(b) == 24, "loss block count")
    diff = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(20261231)
    samples = sorted(math.fsum(rng.choices(diff, k=24)) / 24 for _ in range(8192))
    left, right = st.mean(a), st.mean(b)
    worst = max(diff)
    return (
        left,
        right,
        left / right if right else "NA",
        st.mean(diff),
        samples[204],
        samples[7987],
        int(right > 1e-12 and left > 1.1 * right),
        worst,
        diff.index(worst),
    )


def summary(data, name):
    rows = [r[name] for r in data]
    n = sum(r["n"] for r in rows)

    def per(key):
        return sum(r[key] for r in rows) / n

    timing = [x["time"] / (2 * x["n"]) for x in rows]
    errors = [x["worst"] for x in rows]
    return (
        n,
        per("initial"),
        per("batches"),
        per("rows"),
        per("tickets"),
        max(x["longest"] for x in rows),
        per("chosen"),
        per("loss"),
        max(errors),
        errors.index(max(errors)),
        st.median(timing),
        per("time") / 2,
        per("setup") / 2,
        (per("time") + per("setup")) / 2,
        max(timing),
        timing.index(max(timing)),
    )


def setup(group):
    n = sum(x["job"][3][1] for x in group)
    return (
        n,
        sum(x["slots"] for x in group) / n,
        math.fsum(x["minimum"] for x in group) / n,
        sum(x["prepare"] for x in group) / n,
        max(x["tv"] for x in group),
        max(x["gap"] for x in group),
    )


def tsv(header, rows):
    def field(x):
        return format(x, ".10g") if isinstance(x, float) else str(x)

    names = header.split()
    lines = ["\t".join(names)]
    for row in rows:
        check(len(names) == len(row), "summary width")
        lines.append("\t".join(map(field, row)))
    return "\n".join(lines) + "\n"


def tables(jobs, blocks):
    tests, matrix, prep, loss = [], [], [], []
    for panel in PANELS[1:]:
        groups = {}
        for arm in WORK:
            group = [j for j in jobs if j["job"][0] == panel and j["job"][2] == arm]
            prep.append((panel, arm, *setup(group)))
            data = [measured(blocks[panel, b, arm]) for b in range(24)]
            groups[arm] = data
            for name in MODES:
                matrix.append((panel, arm, name, *summary(data, name)))
            for num, den in (("Direct", "Previous"), ("Linear", "Raw")):
                loss.append((panel, arm, num, den, *errors(data, num, den)))
        for arm, num, den, limit in GATES:
            tests.append((panel, arm, num, den, *timing(groups[arm], num, den, limit)))
    return {
        "matrix.tsv": tsv(
            "panel task mode calls initial batches rows tickets most_tickets first_score mse "
            "worst_error error_block median_ns mean_ns setup_ns total_ns slowest_ns slow_block",
            matrix,
        ),
        "setup.tsv": tsv(
            "panel task roots slots minimum prepare_ns max_tv max_mean_change", prep
        ),
        "tests.tsv": tsv(
            "panel task num den limit wins adjusted_p pass ratio low high pooled worst block",
            tests,
        ),
        "accuracy.tsv": tsv(
            "panel task num den mse reference ratio difference low high review largest_increase block",
            loss,
        ),
    }
