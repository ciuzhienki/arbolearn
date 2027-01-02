# usage: check.py --records DIR [--retrained] [--export DIR]
"""Replay physical masks, evaluate policies, and check all paired and cost summaries."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import statistics as st
import time
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import masked as m
from data import text
from masked import KEY, TABLES, digest, e, require
from stats import sides

NEURAL = ("select", "shared", "fixed", "uniform", "final")
METHODS = (*NEURAL, *TABLES, "tuned")
CONTRASTS = (
    *itertools.product(NEURAL, TABLES),
    *itertools.product(NEURAL[:2], NEURAL[2:]),
    ("select", "shared"),
    ("fixed", "final"),
    ("uniform", "final"),
)
ALPHA = 0.025 / (2 * 576)
Z = st.NormalDist().inv_cdf(1 - ALPHA)


@cache
def upper(k, n):
    """Invert the binomial CDF with its dominant term at the observed count."""
    if k == 0:
        return -math.expm1(math.log(ALPHA) / n)
    if k == n:
        return 1.0
    lo, hi = k / n, 1.0
    coefficient = math.log(math.comb(n, k))
    for _ in range(53):
        p = (lo + hi) / 2
        if p == 1:
            break
        scale = coefficient + k * math.log(p) + (n - k) * math.log1p(-p)
        total = term = 1.0
        for j in range(k, 0, -1):
            term *= j * (1 - p) / ((n - j + 1) * p)
            total += term
            if term < 1e-18:
                break
        if scale + math.log(total) > math.log(ALPHA):
            lo = p
        else:
            hi = p
    return hi


def judge(lo, hi, a, b, risk, reverse):
    if lo > 0.0005 and min(a, b) > 0:
        return "gain" if risk < 0.01 else "forward_risk"
    if hi < -0.0005 and max(a, b) < 0:
        return "loss" if reverse < 0.01 else "reverse_risk"
    if lo > -0.0005 and hi < 0.0005:
        return "parity" if max(risk, reverse) < 0.01 else "risk"
    return "no_useful_gain" if hi < 0.0005 else "open"


def physical(policy, mapping):
    # The worker never receives the assignment of gap queries to latent test states.
    ordered = bytearray(len(policy))
    for i, k in enumerate(mapping):
        ordered[6 * k : 6 * k + 6] = policy[6 * i : 6 * i + 6]
    return bytes(ordered)


@cache
def reference(task, xs):
    model = [
        (a + p * b, p if k % 18 < 12 else 0.0)
        for k, (p, a, b) in enumerate(e.laws(task, xs))
    ]
    q = e.screen.solve(model)[1]
    optimal = []
    for i in range(0, 90, 3):
        scores = q[i : i + 3]
        best = max(scores)
        optimal.extend(best - v <= 1e-10 for v in scores)
    return model, optimal


def indices(row, fixed):
    return (*row.winners, fixed[0], 0, 7, 8, 9, 10, 8 + fixed[1])


def evaluate(row, idx):
    job = row.job
    model, optimal = reference(job.fit.task, job.fit.support)
    observed = job.supported()
    hidden = [
        i
        for i in range(30)
        if not any(observed[k] and optimal[k] for k in range(3 * i, 3 * i + 3))
    ]
    metrics = {}
    anchors, midpoints = job.anchors, job.gap
    for j in dict.fromkeys(idx):
        seen = physical(row.train[j], anchors)
        gap = physical(row.query[j], midpoints)
        hit = sum(optimal[3 * i + seen[i]] for i in hidden)
        missing = sum(not observed[3 * i + a] for i, a in enumerate(seen))
        exact = e.screen.solve(model, seen)[0]
        metrics[j] = (*m.evaluate_gap(job.fit.task, gap), exact, hit, missing)
    return len(hidden), metrics


def selection(key, rows, blind):
    for j, method in enumerate(NEURAL[:2]):
        scores = [row[j] for row in rows]
        count = Counter(i for i, _, _, _ in scores)
        yield (
            *key,
            method,
            len(rows),
            st.fmean(v for _, v, _, _ in scores),
            st.fmean(v - y for _, v, y, _ in scores) if blind else "",
            sum(t for *_, t in scores) if blind else "",
            *(count[k] for k in range(7)),
        )


def selections(row, metrics=None):
    return tuple(
        (
            i,
            row.estimates[j][i],
            metrics[i][4] if metrics else 0.0,
            row.ties[1][i] if metrics else 0,
        )
        for j, i in enumerate(row.winners)
    )


def validation(folder, roots, fixed, header):
    groups = defaultdict(list)
    for row in m.read(folder, "validation", roots["validation"], fixed):
        groups[row.job.key(row.t)].append(selections(row))
    return text(
        [header, *(line for k, v in groups.items() for line in selection(k, v, False))]
    )


def pairs(key, rows, values):
    require(len(rows) == 2048, "blind panel size")
    for left, right in CONTRASTS:
        changes = [
            a - b if abs(a - b) > 1e-10 else 0.0
            for a, b in zip(values[left], values[right], strict=True)
        ]
        a, b = st.fmean(changes[:1024]), st.fmean(changes[1024:])
        n = len(changes)
        mean = st.fmean(changes)
        width = Z * st.stdev(changes) / math.sqrt(n)
        lo, hi = mean - width, mean + width
        wins, ties, losses, minimum, maximum, severe, opposite = sides(changes)
        risk, reverse = upper(severe, n), upper(opposite, n)
        status = judge(lo, hi, a, b, risk, reverse)
        label = (*key, left, right)
        line = (*label, mean, lo, hi, a, b, severe, opposite, risk, reverse, status)
        i = changes.index(minimum)
        j = changes.index(maximum)
        worst = rows[i][0]
        case = (
            *label,
            wins,
            ties,
            losses,
            m.BLIND[i // 1024],
            i % 1024,
            m.RULES[worst[METHODS.index(left)]],
            m.RULES[worst[METHODS.index(right)]],
            minimum,
            m.BLIND[j // 1024],
            j % 1024,
            maximum,
        )
        yield line, case


def results(folder, roots, fixed):
    header = (*KEY, "method", "n", "estimate", "bias", "gap_ties", *m.FIXED)
    output = {"validation.tsv": validation(folder, roots, fixed, header)}
    groups = defaultdict(list)
    diagnostics = defaultdict(list)
    for panel in m.BLIND:
        for row in m.read(folder, panel, roots[panel], fixed):
            key = row.job.key(row.t)
            idx = indices(row, fixed[key])
            hidden, metrics = evaluate(row, idx)
            groups[key].append((idx, hidden, metrics))
            diagnostics[key].append(selections(row, metrics))

    matrix = [
        (
            *KEY,
            "method",
            "n",
            "return",
            "stage_zero",
            "regret",
            "optimal",
            "anchor_return",
            "no_optimal_observed",
            "hit_when_missing",
            "outside_support",
        )
    ]
    ranks = [header]
    labels = (*KEY, "method", "control")
    contrasts = [
        (
            *labels,
            "mean",
            "low",
            "high",
            "a",
            "b",
            "severe",
            "reverse",
            "risk",
            "reverse_risk",
            "verdict",
        )
    ]
    cases = [
        (
            *labels,
            "wins",
            "ties",
            "losses",
            "panel",
            "index",
            "rule",
            "other_rule",
            "minimum",
            "best_panel",
            "best_index",
            "maximum",
        )
    ]
    for key, rows in groups.items():
        ranks.extend(selection(key, diagnostics[key], True))
        n = len(rows)
        eligible = sum(h for _, h, _ in rows)
        values = {}
        for i, name in enumerate(METHODS):
            cols = list(
                zip(*(metrics[idx[i]] for idx, _, metrics in rows), strict=True)
            )
            values[name] = cols[0]
            matrix.append(
                (
                    *key,
                    name,
                    n,
                    *map(st.fmean, cols[:5]),
                    eligible / (30 * n),
                    sum(cols[5]) / eligible if eligible else "",
                    sum(cols[6]) / (30 * n),
                )
            )
        for line, case in pairs(key, rows, values):
            contrasts.append(
                tuple(f"{x:.8f}" if isinstance(x, float) else x for x in line)
            )
            cases.append(case)
    require(len(contrasts) == 577, "incorrect comparison family")
    output.update(
        {
            "matrix.tsv": text(matrix),
            "ranking.tsv": text(ranks),
            "contrasts.tsv": text(contrasts),
            "cases.tsv": text(cases),
        }
    )
    return output


def costs(panels, fixed):
    yield (
        *KEY,
        "method",
        "draws",
        "online_rows",
        "target_rows",
        "probe_rows",
        "backups",
        "fit_bytes",
        "deploy_bytes",
        "sample_ns",
        "train_ns",
        "aggregate_ns",
        "average_ns",
        "planning_ns",
        "ranking_ns",
        "ns_per_state",
    )
    model = e.data.MODEL.size
    table = panels["a"]["table_bytes"]
    for key, (winner, best) in fixed.items():
        task, view, visible, t = key
        group = f"{task}_{view}_{visible}"
        ns = {
            k: sum(panels[p]["ns"][group][str(t)][k] for p in m.BLIND) / 2048
            for k in m.TIMERS
        }
        for name in METHODS:
            method = TABLES[best] if name == "tuned" else name
            neural = method in NEURAL
            selected = method in NEURAL[:2]
            rule = m.FIXED[winner] if name == "fixed" else method
            averages = m.FIXED if selected else (rule,) if rule in m.FIXED else ()
            size = (4 * model + 90 * 8) * neural + len(averages) * model
            size += (selected or not neural) * table
            deployment = (
                model
                if neural
                else {"local": 36, "quadratic": 54, "pooled": 18}[method] * 8
            )
            if selected:
                size += (
                    90 * 16 + 7 * 30 + 7 * 8 + 30 * 8 + 18 * 16 * (method == "shared")
                )
            if not neural:
                size += (
                    18 * 16 + 18 * 8 + 30 * 8
                    if method == "pooled"
                    else 90 * 16 + 90 * 8 + 30 * 8 + (method == "quadratic") * 54 * 8
                )
            aggregate = ns["accumulate"] * (selected or not neural)
            if method in ("select", "local", "quadratic"):
                aggregate += ns["complete"]
            elif method in ("shared", "pooled"):
                aggregate += ns["pool"] + (method == "shared") * ns["share"]
            plan = (
                ns["pooled"]
                if method == "pooled"
                else ns["plan"] + ns["quadratic"] * (method == "quadratic")
            )
            timing = ns[f"chosen_{name}" if selected else f"infer_{rule}"]
            yield (
                *key,
                name,
                30 * t,
                30 * t * neural,
                20 * (1 + t // 28) * neural,
                210 * selected,
                210 * selected + (not neural) * (18 if method == "pooled" else 90),
                size,
                deployment,
                ns["sample"],
                ns["train"] * neural,
                aggregate,
                sum(ns[f"average_{a}"] for a in averages),
                plan * (not neural),
                ns["probe"] + ns[method] if selected else 0.0,
                timing / 96,
            )


def overhead(env):
    yield (
        "panel",
        "bases",
        "jobs",
        "draws",
        "unique_draws",
        "development_draws",
        "updates",
        "online_rows",
        "target_rows",
        "anchor_neural_rows",
        "anchor_table_rows",
        "selection_backups",
        "gap_neural_rows",
        "gap_table_rows",
        "seconds",
        "tuning_seconds",
        "validation_seconds",
    )
    for name, n in m.PANELS.items():
        jobs = n * 12
        blind = name in m.BLIND
        dev = name == "development"
        yield (
            name,
            n * 2,
            jobs,
            jobs * 672 * 30,
            n * 2 * 30 * (672 + 336 + 224),
            n * 2 * 60480 * dev,
            jobs * 672,
            jobs * 672 * 30,
            jobs * 500,
            jobs * 2 * 8 * 30,
            jobs * 2 * 3 * 30,
            jobs * 2 * 2 * 210,
            jobs * 2 * 8 * 96 * blind,
            jobs * 2 * 3 * 96 * blind,
            env["panels"][name]["seconds"],
            env["control_seconds"] * dev,
            env["validation_seconds"] * (name == "validation"),
        )


def metadata(folder, env):
    payload = [("panel", "bytes", "sha256")]
    require(
        all(
            env[k]
            for k in (
                "arch",
                "system",
                "processor",
                "compiler",
                "flags",
                "python",
                "synchronization",
                "contention",
            )
        )
        and env["jobs"] == e.WORKERS
        and env["control_seconds"] > 0
        and env["validation_seconds"] > 0,
        "missing environment",
    )
    panels = env["panels"]
    require(set(panels) == set(m.PANELS), "unexpected panel")
    groups = {
        f"{a}_{b}_{c}"
        for a, b, c in itertools.product(m.TASKS, m.PRESENTATIONS, m.VISIBLE)
    }
    for name in m.PANELS:
        path = folder / f"{name}.bin.gz"
        panel = panels[name]
        require(
            panel["seconds"] > 0
            and set(panel["ns"]) == groups
            and panel["table_bytes"] == panels["a"]["table_bytes"] >= 90 * m.CELL.size
            and digest(path) == panel["sha256"],
            "panel metadata",
        )
        expected = list(range(m.PANELS[name] * 12))
        require(
            sorted(panel["started"]) == expected
            and sorted(panel["finished"]) == expected,
            "missing worker order",
        )
        acc = hashlib.sha256()
        length = 0
        with gzip.open(path, "rb") as raw:
            while block := raw.read(1024 * 1024):
                acc.update(block)
                length += len(block)
        checksum = acc.hexdigest()
        require(checksum == panel["payload"], "payload digest")
        payload.append((name, length, checksum))
        for cell in panel["ns"].values():
            require(set(cell) == set(map(str, m.BUDGETS)), "missing budget")
            for row in cell.values():
                require(
                    set(row) == set(m.TIMERS)
                    and all(x > 0 for k, x in row.items() if k in m.TIMERS[:21])
                    and all(
                        (row[k] > 0 if name in m.BLIND else row[k] == 0)
                        for k in m.TIMERS[21:]
                    ),
                    "wrong timers",
                )
    return text(payload)


def review(folder, retrained=False, export=None):
    require(folder.is_dir(), "missing coverage records")
    files = {x.name for x in folder.iterdir()}
    require(
        files == set(m.FILES),
        f"missing or extra records {sorted(files.symmetric_difference(m.FILES))}",
    )
    require(
        all((folder / k).is_file() and not (folder / k).is_symlink() for k in files),
        "bad record",
    )
    tables = {}
    if not retrained:
        tables["records.sha256"] = m.manifest(folder, m.FILES)
        require(
            export
            or tables["records.sha256"] == (m.HERE / "records.sha256").read_text(),
            "archive mismatch",
        )
    seeds = m.HERE / "seeds.tsv"
    roots = m.roots(seeds)
    env = json.loads((folder / "environment.json").read_text())
    require(
        env["seeds"] == digest(seeds)
        and env["source"] == m.source()
        and env["controls"] == digest(folder / "selected.tsv"),
        "source or seed mismatch",
    )
    tables["payload.tsv"] = metadata(folder, env)
    if not export:
        require(
            (m.HERE / "payload.tsv").read_text() == tables["payload.tsv"],
            "changed payload",
        )
    fixed, tables["development.tsv"] = m.develop(folder, roots["development"])
    tables["selected.tsv"] = m.lock(fixed)
    require(
        (folder / "selected.tsv").read_text() == tables["selected.tsv"],
        "control mismatch",
    )
    if not retrained:
        tables["costs.tsv"] = text(costs(env["panels"], fixed))
        tables["panels.tsv"] = text(overhead(env))
    tables.update(results(folder, roots, fixed))
    if export:
        export.mkdir()
    for name, data in tables.items():
        if export:
            with (export / name).open("x") as file:
                file.write(data)
        else:
            require((m.HERE / name).read_text() == data, f"changed summary {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        usage="check.py --records DIR [--retrained] [--export DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    try:
        review(args.records, args.retrained, args.export)
    except (ValueError, OSError, EOFError, KeyError) as err:
        parser.error(str(err))
    action = "exported" if args.export else "verified"
    print(
        f"Missing action tables {action} in {time.perf_counter() - start:.3f} seconds."
    )
