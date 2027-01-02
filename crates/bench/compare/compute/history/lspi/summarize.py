"""Derive cell summaries from a fully reviewed run. Timings remain separate."""

import itertools
import json
import lzma
import math
import statistics
import sys
from pathlib import Path

METHODS = ("Local", "Quadratic", "Pooled", "FQI", "LSPI")
CONTROLS = METHODS[:-1]
TOL = 1e-10
MEAN = 0.0005
SEVERE = -0.025
N = 32
KEY = ("task", "visible", "stop")


def fmt(x):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return str(int(x))
    if isinstance(x, float):
        return f"{x:.12g}"
    return str(x)


def rows(header, records):
    output = ["\t".join(header)]
    for row in records:
        if len(row) != len(header):
            raise ValueError("malformed summary")
        output.append("\t".join(map(fmt, row)))
    return "\n".join(output) + "\n"


def write(path, text):
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"{path.name} differs")
    else:
        with path.open("x") as out:
            out.write(text)


def winner(means):
    if any(means[m] is None for m in CONTROLS):
        return None
    maximum = max(means[m] for m in CONTROLS)
    return next(m for m in CONTROLS if maximum - means[m] <= TOL)


def paired(reports, control):
    diffs = []
    ceiling = []
    for report in reports:
        lspi = report["scores"]["LSPI"]
        fixed = report["scores"][control]
        if fixed is None:
            continue
        anchor = fixed["return"]
        if lspi is not None:
            diffs.append(lspi["return"] - anchor)
            ceiling.append(diffs[-1])
        else:
            # Only a bound. No policy is supplied for a failed solve.
            ceiling.append(report["optimal"] - anchor)
    wins = sum(x > TOL for x in diffs)
    losses = sum(x < -TOL for x in diffs)
    complete = len(diffs) == len(reports)
    delta = statistics.fmean(diffs) if complete else None
    se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if complete else None
    severe = sum(x <= SEVERE for x in diffs)
    upper = statistics.fmean(ceiling) if len(ceiling) == len(reports) else None
    return (
        len(diffs),
        delta,
        se,
        wins,
        len(diffs) - wins - losses,
        losses,
        min(diffs, default=None),
        severe,
        upper,
        complete and delta >= MEAN,
        complete and delta >= -MEAN and severe == 0,
    )


def cell(key, data):
    reports = [score for _, score, _ in data]
    if sorted(r["history"] for r in reports) != list(range(N)):
        raise ValueError("missing histories")
    output = []
    means = {}
    for method in METHODS:
        scores = [r["scores"][method] for r in reports]
        fits = [w["fits"][method] for w, _, _ in data]
        ok = sum(f["status"] == "ok" for f in fits)
        if ok != sum(score is not None for score in scores):
            raise ValueError("unscored fit")
        cycles = sum(f["status"] == "cycle" for f in fits)
        limit = sum(f["status"] == "limit" for f in fits)

        def mean(field, scores=scores, ok=ok):
            return statistics.fmean(s[field] for s in scores) if ok == N else None

        means[method] = mean("return")
        output.append(
            (
                *key,
                method,
                ok,
                cycles,
                limit,
                N - ok - limit - cycles,
                means[method],
                mean("regret"),
                mean("suboptimal"),
                mean("unsupported"),
            )
        )
    fixed = winner(means)
    contrasts = []
    for method in CONTROLS:
        contrasts.append((*key, method, method == fixed, *paired(reports, method)))
    gate = next((row for row in contrasts if row[4]), None)
    passed = gate is not None and gate[-1]
    return output, contrasts, (*key, fixed, passed, key[1] == 1)


def times(data):
    counts = sum(w["count_ns"] for w, _, _ in data)
    setup = sum(w["linear_ns"] for w, _, _ in data)
    for method in METHODS:
        fits = [w["fits"][method] for w, _, _ in data]
        raw = [f["ns"] for f in fits]
        use_linear = method in ("FQI", "LSPI")
        charged = [
            ns + (w["linear_ns"] if use_linear else 0)
            for ns, (w, _, _) in zip(raw, data, strict=True)
        ]
        iters = [len(f["moves"]) for f in fits]
        yield (
            method,
            len(raw),
            sum(iters),
            max(iters),
            counts,
            setup if use_linear else 0,
            sum(raw),
            sum(charged) + counts,
            statistics.median(charged),
            sorted(charged)[math.ceil(len(charged) * 0.95) - 1],
            max(charged),
        )


def diagnostics(key, data):
    ranks = [r for _, _, r in data]
    for method in ("LSPI", "FQI"):
        fits = [w["fits"][method] for w, _, _ in data]
        checks = [v for f in fits for v in f["checks"]]
        yield (
            *key,
            method,
            min(ranks),
            sum(r < 18 for r in ranks),
            min(len(f["moves"]) for f in fits),
            max(len(f["moves"]) for f in fits),
            sum(len(f["moves"]) for f in fits),
            max((v[0] for v in checks), default=None),
            max((v[1] for v in checks), default=None),
        )


def make(directory, target):
    meta = json.loads((directory / "metadata.json").read_text())
    audit = json.loads((directory / "audit.json").read_text())
    with (
        lzma.open(directory / "worker.jsonl.xz", "rt") as raw,
        lzma.open(directory / "scores.jsonl.xz", "rt") as scores,
    ):
        data = list(
            zip(
                map(json.loads, raw),
                map(json.loads, scores),
                audit["ranks"],
                strict=True,
            )
        )
    if len(data) != N * 8:
        raise ValueError("readout count")
    summary = []
    contrasts = []
    checks = []
    diagnostics_rows = []
    for key in itertools.product(("recovery", "throughput"), (1, 2), ("early", "late")):
        subset = [r for r in data if tuple(r[1][k] for k in KEY) == key]
        means, pairs, gate = cell(key, subset)
        summary.extend(means)
        contrasts.extend(pairs)
        checks.append(gate)
        diagnostics_rows.extend(diagnostics(key, subset))
    complete = all(row[4] == N for row in summary)
    primary = all(gate[-2] for gate in checks if gate[-1])
    late = [
        s["sweeps"] for _, s, _ in data if s["visible"] == 1 and s["stop"] == "late"
    ]
    distinct = 30 * sum(n + n // 2 for n in late)
    reads = 60 * sum(late)
    target.mkdir(exist_ok=True)
    tables = {
        "summary": (
            (
                *KEY,
                "method",
                "ok",
                "cycles",
                "limit",
                "numeric",
                "mean_return",
                "mean_regret",
                "suboptimal_of_30",
                "unsupported_of_30",
            ),
            summary,
        ),
        "contrasts": (
            (
                *KEY,
                "control",
                "fixed",
                "scored",
                "mean_diff",
                "paired_se",
                "wins",
                "ties",
                "losses",
                "min_observed",
                "severe_observed",
                "oracle_upper_mean",
                "useful_gain",
                "within_budget_gate",
            ),
            contrasts,
        ),
        "diagnostics": (
            (
                *KEY,
                "method",
                "min_rank",
                "rank_below_18",
                "min_steps",
                "max_steps",
                "solves",
                "max_condition",
                "max_residual",
            ),
            diagnostics_rows,
        ),
        "decision": ((*KEY, "fixed_control", "return_gate", "primary"), checks),
        "budget": (
            (
                "independent_histories",
                "distinct_draws",
                "training_reads",
                "readouts_per_method",
                "all_fits_ok",
                "primary_pass",
                "h14_eligible",
            ),
            [
                (
                    2 * N,
                    distinct,
                    reads,
                    len(data),
                    complete,
                    primary,
                    complete and primary,
                )
            ],
        ),
        "costs": (
            (
                "method",
                "readouts",
                "solves",
                "max_solves_per_fit",
                "accumulation_ns",
                "linear_setup_ns",
                "readout_ns",
                "standalone_ns",
                "stop_median_ns",
                "stop_p95_ns",
                "stop_max_ns",
            ),
            times(data),
        ),
        "stages": (
            ("sampler_ns", "worker_ns", "scoring_ns", "review_ns"),
            [
                (
                    meta["sampler_ns"],
                    meta["worker_ns"],
                    meta["scoring_ns"],
                    audit["review_ns"],
                )
            ],
        ),
    }
    for name, (header, records) in tables.items():
        write(target / (name + ".tsv"), rows(header, records))
    print("H14 eligible" if complete and primary else "Stop before H14")


if __name__ == "__main__":
    make(Path(sys.argv[1]), Path(sys.argv[2]))
