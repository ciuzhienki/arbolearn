"""Construct compact, machine-checkable tables from complete paired records."""

import math
from statistics import geometric_mean, median

from audit.recompute import audit
from effects import group_effects, sensitivity, summaries
from jobs import MODES, PROBLEM, SIGNALS, require
from records import read
from telemetry import read as hardware


def verify_independent(records, cases, results):
    other = audit(records)
    for precision, *row in results:
        t = other[str(precision)]
        compare = [
            t["panels"]["a"],
            t["panels"]["b"],
            t["upload_median"],
            t["geometric"],
            *t["interval95"],
            t["tests"]["1.0"]["adjusted"],
            t["tests"]["0.85"]["adjusted"],
            *(t["signals"][s]["geometric"] for s in PROBLEM),
            *(t["controls"][s]["geometric"] for s in ("dense", "flat", "warm", "tail")),
            int(t["primary_pass"]),
        ]
        members = [c for c in cases if c.precision == precision and c.signal in PROBLEM]
        for x, y in zip(
            row[: len(compare)] + group_effects(members, "resident"),
            compare + t["family_logs"],
            strict=True,
        ):
            require(
                math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-12),
                "independent disagreement",
            )


def summary(cases):
    for p in (0, 1):
        for label in ("primary", *SIGNALS, "zero"):
            names = PROBLEM if label == "primary" else [label]
            group = [c for c in cases if c.precision == p and c.signal in names]
            if not group:
                continue
            for mode in MODES:
                ratios = {c.name: c.ratio(mode) for c in group}
                worst = max(ratios, key=ratios.get)
                clocks = []
                for arm in (1, 2):
                    timed = sorted(pair[arm] for c in group for pair in c.pairs[mode])
                    clocks.extend(
                        (
                            median(timed) / 1000,
                            timed[math.ceil(0.95 * len(timed)) - 1] / 1000,
                        )
                    )
                yield (
                    p,
                    label,
                    mode,
                    len(group),
                    sum(x < 1 for x in ratios.values()),
                    median(ratios.values()),
                    geometric_mean(ratios.values()),
                    *(geometric_mean(c.ratio(mode, j) for c in group) for j in (0, 1)),
                    worst,
                    ratios[worst],
                    *clocks,
                )


def detail(cases):
    for c in sorted(cases, key=lambda x: x.name):
        old = c.work[3] * c.steps
        w, h, slots, _, changed, m, low, replay, whole, aligned, packed = c.work
        yield (
            c.name,
            c.planes,
            c.lanes,
            c.steps,
            c.gamma,
            c.lam,
            w,
            h,
            slots * 8,
            changed,
            m,
            low,
            old,
            replay,
            whole,
            aligned,
            packed,
            *(median(r[i] for r in c.serial) / 1000 for i in (1, 0)),
            *(median(pair[i] for pair in c.pairs["resident"]) / 1000 for i in (1, 2)),
            *(c.ratio(mode) for mode in MODES),
            c.gap,
        )


def startup(starts):
    for name, (old, new) in sorted(starts.items()):
        for index, mode in enumerate(("first", "second")):
            previous = [x[index] / 1e6 for x in old]
            active = [x[index] / 1e6 for x in new]
            yield (
                name,
                mode,
                median(previous),
                median(active),
                median(active) / median(previous),
                min(previous),
                max(previous),
                min(active),
                max(active),
            )


def replay(cases, repeated):
    by_id = {c.name: c for c in repeated}
    for c in cases:
        if c.name in by_id:
            for mode in MODES:
                yield c.name, mode, c.ratio(mode), by_id[c.name].ratio(mode)


def totals(cases):
    for p in (0, 1):
        for group, labels in (
            ("factorial", SIGNALS),
            ("primary", PROBLEM),
            ("sign", ("zero",)),
        ):
            items = [c for c in cases if c.precision == p and c.signal in labels]
            if not items:
                continue
            yield (
                p,
                group,
                len(items),
                sum(c.lanes * c.steps for c in items),
                sum(c.work[3] for c in items),
                sum(c.work[6] for c in items),
                sum(c.work[3] * c.steps for c in items),
                *(sum(c.work[i] for c in items) for i in (7, 8, 9, 10)),
                max(c.gap for c in items),
            )


def table(header, rows):
    def fmt(x):
        return f"{x:.9g}" if isinstance(x, float) else str(x)

    fields = header.split()
    lines = ["\t".join(fields)]
    for row in rows:
        require(len(row) == len(fields), f"wrong output shape {row}")
        lines.append("\t".join(map(fmt, row)))
    return "\n".join(lines) + "\n"


def build(records):
    cases, starts, repeated = read(records)
    metadata, machine = hardware(records, repeated)
    result = list(summaries(cases, repeated))
    verify_independent(records, cases, result)
    tables = {
        "decision": table(
            "precision a b upload gm lo hi p1_adj p85_adj island shift sparse dense flat warm tail primary controls signal_check repeat_harm",
            result,
        ),
        "contrasts": table(
            "precision signal mode gm lo hi shape0 shape1 shape2 shape3 shape4 shape5 shape6 shape7",
            sensitivity(cases),
        ),
        "timing": table(
            "precision signal mode cases faster median gm earlier_first local_first worst max_ratio old_us old_p95_us local_us local_p95_us",
            summary(cases),
        ),
        "cases": table(
            "case planes lanes steps gamma lambda width horizon guess_bytes D M low_only whole_rows replay_rows warp_rows aligned packed cpu_us serial_us whole_us local_us resident warm upload cpu_gap",
            detail(cases),
        ),
        "work": table(
            "precision signal cases rows failed_lanes low_only whole_rows replay_rows warp_rows aligned packed max_cpu_gap",
            totals(cases),
        ),
        "startup": table(
            "case mode old_ms local_ms ratio old_min old_max local_min local_max",
            startup(starts),
        ),
        "device": table("metric n min median mean max", machine),
    }
    if repeated:
        tables["repeat"] = table("case mode original repeat", replay(cases, repeated))
    print(metadata["gpu"], metadata["binary"])
    print(tables["decision"].strip())
    return tables, cases
