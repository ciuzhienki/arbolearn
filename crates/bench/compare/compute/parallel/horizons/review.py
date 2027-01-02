"""Check complete forecast panels, reconstruct schedule selection, and compare reports."""

import argparse
import csv
import hashlib
import io
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path

import design as d
import ledger
import paired

HERE = d.HERE
FORMAT = ".10g"
TESTS = tuple(itertools.product(d.HORIZONS, d.TARGETS, d.RULES))
HEAD = "horizon target rule"
ERROR_KEYS = "value_error probability_error gap_error gain loss remaining worst_gap"
BOUND_KEYS = "value_bound execution_bound gap_bound readout plain weighted signed"
REASONS = (
    "executed predicted probability greedy proof_execution proof_value "
    "proof_probability proof_sign"
)


def numeric(x):
    return format(x, FORMAT) if isinstance(x, float) else str(x)


def table(header, data):
    n = len(header.split())
    parts = [header.replace(" ", "\t")]
    for row in data:
        tokens = list(map(numeric, row))
        d.require(len(tokens) == n, (header, tokens))
        parts.append("\t".join(tokens))
    return ("\n".join(parts) + "\n").encode()


def avg(items):
    data = list(items)
    return math.fsum(data) / len(data)


def batches(panel, records, selection, alternatives):
    path = records / panel
    refs = dict(ledger.references(panel, path))
    selected = defaultdict(set)
    for (h, target, rule), p in selection.items():
        selected[h, p.canonical()].add((h, target, rule))
    data = {k: {} for k in TESTS}
    choices = None if panel == "development" else selection
    for key, p, row in d.observations(panel, path, choices):
        v = ledger.audit(key, p, row, refs[key])
        i, family, h, price = key
        for test in selected.get((h, p), ()):
            data[test][i, family, price] = v
        if choices is None:
            for target in d.TARGETS:
                if not v[target]:
                    alternatives[h, p, target].add(i)
    expected = d.COUNTS[panel] * (6 if panel == "blind" else 4)
    d.require(all(len(v) == expected for v in data.values()), panel)
    return data, refs


def choices_report(selection, failed):
    """Serialize the complete alternative table on demand, including shared zeroes."""
    for h in d.HORIZONS:
        for p in d.grid(h):
            counts = [len(failed[h, p, t]) for t in d.TARGETS]
            yield (
                h,
                *p,
                p.passes,
                p.depth(h),
                int(p.eligible(h)),
                *counts,
                sum(s.canonical() == p for (j, _, _), s in selection.items() if h == j),
            )


def contrasts(values):
    """Group six matched root differences before sharing the paired label draws."""
    labels = [[] for _ in range(paired.LABELS)]
    for (label, _, _), v in values.items():
        labels[label].append(v["root"])
    d.require(all(len(series) == 6 for series in labels), "blind cluster")
    return [avg(series) for series in labels]


def classify(h, target, values):
    bad = set()
    actual = set()
    reasons = Counter()
    for (i, _, _), v in values.items():
        errors = ledger.failures(v, h, target)
        if not v[target]:
            bad.add(i)
            for k, fail in errors.items():
                if fail:
                    reasons[k] += 1
                    if not k.startswith("proof_"):
                        actual.add(i)
    return bad, actual, reasons


def decide(selection, panels):
    series = [contrasts(panels["blind"][key]) for key in TESTS]
    intervals = paired.intervals(series)
    for key, sample, ci in zip(TESTS, series, intervals, strict=True):
        h, target, _ = key
        p = selection[key]
        counts = [classify(h, target, panels[panel][key]) for panel in d.COUNTS]
        failed = [len(t[0]) for t in counts]
        met = p.eligible(h)
        blind, actual, _ = counts[-1]
        v = list(panels["blind"][key].values())
        yield (
            *key,
            p.passes,
            p.depth(h),
            int(met),
            *failed,
            len(actual),
            len(blind - actual),
            paired.limits(len(blind)),
            int(met and not any(failed)),
            avg(sample),
            *ci,
            max(0.0, -min(r["root"] for r in v)),
            sum(r["root"] < -1e-4 for r in v),
            max(r["loss"] for r in v),
            sum(r["loss"] > 1e-4 for r in v),
        )


def outcomes(panels):
    for panel, results in panels.items():
        for key in TESTS:
            h, target, _ = key
            items = results[key]
            bad, actual, why = classify(h, target, items)
            v = list(items.values())
            fail = sum(1 - r[target] for r in v)
            yield (
                panel,
                *key,
                len(v),
                fail,
                len(bad),
                len(actual),
                len(bad - actual),
                *(why[k] for k in REASONS.split()),
                *(
                    sum(r[k] for r in v)
                    for k in ("changed", "near", "ties", "uncertain")
                ),
                *(max(r[k] for r in v) for k in ERROR_KEYS.split()),
                *(max(r[k] for r in v) for k in BOUND_KEYS.split()),
            )


def split(values):
    groups = defaultdict(list)
    for (i, f, rate), v in values.items():
        groups[f, rate].append((i, v))
    return groups


def families(blind):
    for key, items in blind.items():
        _, target, _ = key
        for (family, rate), group in sorted(split(items).items()):
            rows = [v for _, v in group]
            yield (
                *key,
                family,
                rate,
                len(rows),
                sum(1 - r[target] for r in rows),
                sum(v["changed"] for v in rows),
                sum(v["near"] for v in rows),
                *(
                    avg(v[k] for v in rows)
                    for k in ("root", "regret", "greedy_delta", "mode_delta")
                ),
                min(v["root"] for v in rows),
                *(max(v[k] for v in rows) for k in ERROR_KEYS.split()),
            )


def extreme(blind):
    for key, items in blind.items():
        for metric in ("loss", "root", "worst_gap", "execution_bound"):
            picker = min if metric == "root" else max
            loc = picker(items, key=lambda k: items[k][metric])
            row = items[loc]
            yield (
                *key,
                metric,
                *loc,
                row[metric],
                row["loss_time"] if row["loss"] else "-",
                row["loss_state"] if row["loss"] else "-",
                row["loss"],
                row["root"],
                row["changed"],
                row["worst_gap"],
                row["strict"],
                row["policy"],
            )


def costs(selection):
    for key, p in selection.items():
        h = key[0]
        m = h // p.stride
        charges = ledger.work(h, p)
        d.require(list(charges) == ledger.WORK.split(), "work")
        yield (
            *key,
            p.start,
            p.stride,
            p.rounds,
            m,
            p.passes,
            p.depth(h),
            *charges.values(),
            m,
            m - 1,
            2 * h,
            4 * h,
            h,
            96 * h,
            192 * h,
            96 * h + 128 * m,
        )


def controls(refs):
    for panel, results in refs.items():
        counts = defaultdict(list)
        for (_, f, h, inverse), r in results.items():
            counts[h, f, inverse].append(r)
        for case, rows in sorted(counts.items()):
            paths = Counter(v["path"] for v in rows)
            yield (
                panel,
                *case,
                len(rows),
                *(
                    avg(v[k] for v in rows)
                    for k in ("prior", "immediate", "myopic", "serial", "hard")
                ),
                sum(v["reversals"] for v in rows),
                sum(v["serial_ties"] for v in rows),
                paths["Prepared"],
                paths["Scaled"],
                paths["RepeatedScaled"],
                max(v["serial_error"] for v in rows),
                max(v["reference_value_bound"] for v in rows),
                max(v["reference_return_bound"] for v in rows),
                sum(1 - v["reference_strict"] for v in rows),
                sum(1 - v["reference_policy"] for v in rows),
            )


def port(records, refs, blind, selection):
    """One preselected label. Count changes in loss location separately."""
    path = records / "x86"
    expected = [key for key in refs if key[0] == 0]
    checks = defaultdict(list)
    with (path / "models.tsv").open() as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        d.require(
            rows.fieldnames == (ledger.IDENTITY + " " + ledger.BASELINE).split(),
            "models",
        )
        other = {}
        for key, row in zip(expected, rows, strict=True):
            d.require(d.case(row) == key and None not in row, key)
            v = {k: ledger.number(row, k) for k in ledger.BASELINE.split()}
            other[key] = v
            for k, x in v.items():
                y = refs[key][k]
                checks["models", k].append(
                    0 if x == y else (1 if k == "path" else abs(float(x) - float(y)))
                )
    plans = d.schedules(selection)
    cases = ((key, p) for key in expected for p in plans[key[2]])
    index = {(k[0], p.canonical()): k for k, p in selection.items()}
    with (path / "plans.tsv").open() as stream:
        data = csv.DictReader(stream, delimiter="\t")
        d.require(tuple(data.fieldnames or ()) == ledger.INPUTS, "port columns")
        for (key, p), row in zip(cases, data, strict=True):
            d.require(None not in row and None not in row.values(), "port row")
            i, f, h, rate = key
            d.require(d.case(row) == key and d.Plan.read(row) == p, (key, p))
            d.require(
                int(row["depth"]) == p.depth(h) and int(row["passes"]) == p.passes, key
            )
            v = ledger.audit(key, p, row, other[key])
            arm = blind[index[h, p]][i, f, rate]
            for k, x in v.items():
                checks["plans", k].append(abs(x - arm[k]))
    for (kind, k), errors in sorted(checks.items()):
        yield kind, k, len(errors), sum(x != 0 for x in errors), max(errors)


def report(records, full=False):
    selection = d.selected(HERE / "selected.tsv")
    development = io.StringIO()
    d.pick(records / "development", development)
    d.require(
        development.getvalue().encode() == (HERE / "selected.tsv").read_bytes(),
        "selection",
    )
    alternatives = defaultdict(set)
    refs = {}
    panels = {}
    for panel in d.COUNTS:
        d.seeds(panel)
        panels[panel], refs[panel] = batches(panel, records, selection, alternatives)
    blind = panels["blind"]
    grid = table(
        "horizon rule start stride rounds passes depth eligible strict_failed "
        "policy_failed selections",
        choices_report(selection, alternatives),
    )
    if full:
        yield "grid.tsv", grid
    yield "grid.sha256", (hashlib.sha256(grid).hexdigest() + "  grid.tsv\n").encode()
    yield (
        "matrix.tsv",
        table(
            f"{HEAD} passes depth eligible development validation blind measured proof_only "
            "upper opportunity mean lower_ci upper_ci worst_root_loss root_losses "
            "worst_conditional_loss conditional_losses",
            decide(selection, panels),
        ),
    )
    yield (
        "outcomes.tsv",
        table(
            f"panel {HEAD} instances failed labels measured proof_only {REASONS} changed near ties "
            f"uncertain {ERROR_KEYS} {BOUND_KEYS}",
            outcomes(panels),
        ),
    )
    yield (
        "families.tsv",
        table(
            f"{HEAD} family inverse instances failed changed near root regret greedy_delta mode_delta "
            f"worst_root {ERROR_KEYS}",
            families(blind),
        ),
    )
    yield (
        "extreme.tsv",
        table(
            f"{HEAD} criterion label family inverse score loss_time loss_state loss root changed "
            "worst_gap strict policy",
            extreme(blind),
        ),
    )
    yield (
        "costs.tsv",
        table(
            f"{HEAD} start stride rounds blocks passes depth {ledger.WORK} initial residuals writes "
            "forecast_actions audit_steps input_bytes serial_bytes block_bytes_upper",
            costs(selection),
        ),
    )
    yield (
        "controls.tsv",
        table(
            "panel horizon family inverse cases prior immediate myopic serial hard reversals ties "
            "prepared scaled retries serial_error value_bound execution_bound strict_failed policy_failed",
            controls(refs),
        ),
    )
    yield (
        "ports.tsv",
        table(
            "table field rows different maximum",
            port(records, refs["blind"], blind, selection),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, help="new directory for tables and full grid"
    )
    args = parser.parse_args()
    if args.output:
        args.output.mkdir()
    for name, data in report(args.records, args.output is not None):
        if args.output:
            (args.output / name).write_bytes(data)
        else:
            d.require((HERE / "tables" / name).read_bytes() == data, name)
        print(name, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
