# usage: check.py --records DIR [--retrained] [--export DIR]
"""Rebuild decisions, test paired shortfalls, and account for conditional inference."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import statistics as st
import time
from collections import Counter, defaultdict
from decimal import Decimal
from functools import cache
from pathlib import Path

import blend as b
import gate
from blend import CANDIDATES, NAMES, POLICIES, digest, e, require
from gate import text
from stats import sides

CONTRASTS = (
    *(("adaptive", k) for k in POLICIES[1:6]),
    *(("fixed", k) for k in POLICIES[3:6]),
    ("coverage", "fixed"),
)
ALPHA = 0.015 / 360
Z = st.NormalDist().inv_cdf(1 - 0.02 / 360)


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


def physical(policy, mapping):
    # The worker never receives the assignment of gap queries to latent test states.
    ordered = bytearray(len(policy))
    for i, k in enumerate(mapping):
        ordered[6 * k : 6 * k + 6] = policy[6 * i : 6 * i + 6]
    return bytes(ordered)


@cache
def optimum(task):
    laws = e.laws(task, e.MIDPOINTS)
    cost = [0.0] * 98
    for i in reversed(range(96)):
        j = i + 2 - i % 2
        cost[i] = max(
            r
            + p * m
            + (0.95 * ((1 - p) * cost[j] + p * cost[j + 1]) if i % 6 < 4 else 0)
            for p, r, m in laws[3 * i : 3 * i + 3]
        )
    actions = bytearray(96)
    for row in b.m.prior.prior.reference(task):
        actions[row[0]] = row[4].index(0.0)
    optimal = b.m.evaluate_gap(task, bytes(actions))[0]
    require(abs(optimal - st.fmean(cost[:96])) < 1e-12, "optimal return")
    return optimal


@cache
def tail(improved, harmed):
    # Integer coefficients and a decimal ratio also preserve tails below the f64 range.
    n = improved + harmed
    if not n:
        return Decimal(1)
    term = total = 1
    for k in range(1, harmed + 1):
        term = term * (n - k + 1) // k
        total += term
    return Decimal(total) / Decimal(1 << n)


def verdict(bound, a, z, reduction, ra, rz, p, risk):
    gain = bound > 0.0005 and min(a, z) > 0
    safer = (
        bound > -0.0005
        and min(ra, rz) > 0
        and reduction >= 0.01
        and p < Decimal(15) / 360000
    )
    label = (
        "both"
        if gain and safer
        else "return"
        if gain
        else "shortfall"
        if safer
        else "open"
    )
    return label + "_risk" if risk >= 0.01 and label != "open" else label


def estimate(values):
    n = len(values) // 2
    return st.fmean(values), st.fmean(values[:n]), st.fmean(values[n:])


def compare(key, choices, values):
    n = len(choices)
    require(n == 2048, "blind panel size")
    for left, right in CONTRASTS:
        label = (*key, left, right)
        v, w = values[left], values[right]
        changes = [
            x - y if abs(x - y) > 1e-10 else 0.0
            for x, y in zip(v[0], w[0], strict=True)
        ]
        reduction = [y - x for x, y in zip(v[4], w[4], strict=True)]
        delta, a, z = estimate(changes)
        red, ra, rz = estimate(reduction)
        width = Z * st.stdev(changes) / math.sqrt(n)
        lo, hi = delta - width, delta + width
        wins, ties, losses, minimum, maximum, severe, opposite = sides(changes)
        risk, reverse = upper(severe, n), upper(opposite, n)
        pos, neg = reduction.count(1), reduction.count(-1)
        p, q = tail(pos, neg), tail(neg, pos)
        forward = verdict(lo, a, z, red, ra, rz, p, risk)
        back = verdict(-hi, -a, -z, -red, -ra, -rz, q, reverse)
        line = (
            *label,
            delta,
            lo,
            hi,
            a,
            z,
            red,
            ra,
            rz,
            pos,
            neg,
            f"{p:.9e}",
            f"{q:.9e}",
            severe,
            opposite,
            risk,
            reverse,
            forward,
            back,
        )
        i, j = changes.index(minimum), changes.index(maximum)
        pair = [choices[i][POLICIES.index(k)] for k in (left, right)]
        case = (
            *label,
            wins,
            ties,
            losses,
            b.BLIND[i // 1024],
            i % 1024,
            *pair,
            minimum,
            b.BLIND[j // 1024],
            j % 1024,
            maximum,
        )
        yield line, case


def rank(order):
    n = len(order)
    return 1 - 6 * sum((k - j) ** 2 for k, j in enumerate(order)) / (n * (n * n - 1))


def diagnostic(row, plan):
    job = row.job
    coverage = row.coverage
    quality = row.quality
    upper_side = False
    if plan[5]:
        upper_side = (coverage if plan[5] == 1 else quality) > b.struct.unpack(
            "<d", plan[6].to_bytes(8, "little")
        )[0]
    return (
        job.distortion,
        coverage,
        quality,
        rank(job.anchors),
        rank(job.query),
        int(upper_side),
        int(coverage > 1.5),
    )


def results(folder, roots, controls):
    groups = defaultdict(list)
    diagnostics = defaultdict(list)
    calls = Counter()
    for panel in b.BLIND:
        for row in b.read(folder, panel, roots[panel], controls):
            job = row.job
            task = job.fit.task
            key = (task, job.view, row.t)
            require(
                len(groups[key]) == (1024 if panel == "b" else 0) + job.fit.index,
                "panel order",
            )
            mapping = job.query
            scores = {}
            for policy in set(row.policies):
                result = b.m.evaluate_gap(task, physical(policy, mapping))
                gap = optimum(task) - result[0]
                require(gap >= -1e-10, "value exceeds optimal")
                scores[policy] = (
                    *result,
                    int(gap >= 0.025),
                    int(abs(gap - 0.025) <= 0.001),
                )
            groups[key].append((row.choices, [scores[pi] for pi in row.policies]))
            item = diagnostic(row, controls[task, row.t])
            diagnostics[*key, "all"].append(item)
            if job.view == "transfer":
                diagnostics[*key, int(4 * job.distortion)].append(item)
            calls[panel] += (
                7
                if job.fit.index == 0
                else len({CANDIDATES[k][0] for k in row.choices} - {None})
            )

    routes = [
        (
            *NAMES,
            "quartile",
            "n",
            "distortion",
            "coverage",
            "quality",
            "anchor_rho",
            "query_rho",
            "adaptive_high",
            "coverage_high",
            "p25",
            "median",
            "p75",
        )
    ]
    for key, rows in diagnostics.items():
        cols = list(zip(*rows, strict=True))
        sorted_scores = sorted(cols[2])
        cuts = [sorted_scores[math.ceil(i * len(rows) / 4) - 1] for i in (1, 2, 3)]
        routes.append((*key, len(rows), *map(st.fmean, cols), *cuts))

    matrix = [
        (
            *NAMES,
            "method",
            "n",
            "return",
            "stage_zero",
            "regret",
            "optimal",
            "shortfall",
            "near_cut",
            "optimal_return",
            "weight",
            "choices",
        )
    ]
    labels = (*NAMES, "method", "control")
    contrasts = [
        (
            *labels,
            "mean",
            "low",
            "high",
            "a",
            "b",
            "reduction",
            "red_a",
            "red_b",
            "improved",
            "harmed",
            "p",
            "reverse_p",
            "severe",
            "opposite",
            "risk",
            "reverse_risk",
            "forward",
            "reverse",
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
            "choice",
            "control_id",
            "minimum",
            "best_panel",
            "best_index",
            "maximum",
        )
    ]
    counts = {}
    for key, rows in groups.items():
        choices = [c for c, _ in rows]
        values = {}
        for j, method in enumerate(POLICIES):
            cols = list(zip(*(results[j] for _, results in rows), strict=True))
            ids = Counter(r[j] for r in choices)
            counts[key, method] = ids
            values[method] = cols
            weights = st.fmean(CANDIDATES[r[j]][2] for r in choices)
            hist = ",".join(f"{i}={ids[i]}" for i in sorted(ids))
            matrix.append(
                (
                    *key,
                    method,
                    len(rows),
                    *map(st.fmean, cols[:4]),
                    sum(cols[4]),
                    sum(cols[5]),
                    optimum(key[0]),
                    weights,
                    hist,
                )
            )
        for line, case in compare(key, choices, values):
            contrasts.append(line)
            cases.append(case)
    require(len(contrasts) == 181, "wrong comparison family")
    return (
        {
            "matrix.tsv": text(matrix),
            "routing.tsv": text(routes),
            "contrasts.tsv": text(contrasts),
            "cases.tsv": text(cases),
        },
        counts,
        calls,
    )


def tuning(method, t):
    # Standalone costs for one task at one budget. Never add these to the shared panel totals.
    jobs = 0 if method == "pooled" else 4 * sum(b.PANELS[p] for p in b.DEV)
    neural = jobs * (method != "table")
    tabular = jobs * (method != "neural")
    candidates = {"table": 3, "neural": 7, "interior": 147}.get(method, 157)
    return (
        jobs * 30 * t,
        jobs // 4 * 24192,
        neural,
        neural * 30 * t,
        neural * 20 * (1 + t // 28),
        tabular * 108,
        neural * 7 * 12,
        tabular * 3 * 12,
        jobs * candidates * 12,
    )


def costs(panels, controls, counts):
    yield (
        *NAMES,
        "method",
        "draws",
        "online_rows",
        "target_rows",
        "averages",
        "table_backups",
        "fit_bytes",
        "deploy_bytes",
        "sample_ns",
        "train_ns",
        "aggregate_ns",
        "average_ns",
        "planning_ns",
        "features_ns",
        "routing_ns",
        "neural_rows",
        "table_rows",
        "decision_ns",
        "ns_per_state",
        "dev_draws",
        "dev_labels",
        "dev_fits",
        "dev_online",
        "dev_target",
        "dev_planner_backups",
        "dev_neural_rows",
        "dev_table_rows",
        "dev_policy_backups",
    )
    model = e.data.MODEL.size
    for ((task, view, t), method), ids in counts.items():
        plan = controls[task, t]
        feature = plan[5] if method == "adaptive" else int(method == "coverage")
        options = (
            plan[7:9]
            if method == "adaptive"
            else plan[3:5]
            if method == "coverage"
            else tuple(ids)
        )
        require(set(ids) <= set(options) and ids.total() == 2048, "wrong accounting")
        networks = {CANDIDATES[i][0] for i in options} - {None}
        tables = {CANDIDATES[i][1] for i in options} - {None}
        neural = bool(networks)
        empirical = bool(tables or feature)
        group = f"{task}_{view}"
        ns = {
            k: sum(panels[p]["ns"][group][str(t)][k] for p in b.BLIND) / 2048
            for k in b.TIMERS
        }
        size = (
            (4 * model + 90 * 8) * neural
            + len(networks) * model
            + panels["a"]["table_bytes"] * empirical
        )
        # Both leaf averages must exist before routing. Plan only the selected leaf.
        size += max(
            12 * 8 * (feature == 2),
            (90 * 16 + 90 * 8 + 30 * 8 + 54 * 8 * (1 in tables))
            * bool(tables & {0, 1}),
            (18 * 16 + 18 * 8 + 30 * 8) * (2 in tables),
        )
        deploy = planning = backups = nrows = trows = 0
        for k, count in ids.items():
            n, j, _ = CANDIDATES[k]
            rate = count / 2048
            deploy += rate * (
                (n is not None) * model + {None: 0, 0: 36 * 8, 1: 54 * 8, 2: 18 * 8}[j]
            )
            nrows += rate * (n is not None) * 96
            trows += rate * (j is not None) * 96
            if j is not None:
                cost = (
                    ns["pool"] + ns["pool_plan"]
                    if j == 2
                    else ns["completion"] + ns["local_plan"] + ns["regress"] * (j == 1)
                )
                planning += rate * cost
                backups += rate * (18 if j == 2 else 90)
        require(96 <= nrows + trows <= 192, "deployment calls")
        yield (
            task,
            view,
            t,
            method,
            30 * t,
            30 * t * neural,
            20 * (1 + t // 28) * neural,
            len(networks),
            backups,
            size,
            deploy,
            ns["sample"],
            ns["train"] * neural,
            ns["aggregate"] * empirical,
            sum(ns["average_" + b.FIXED[k]] for k in sorted(networks)),
            planning,
            ns["quality"] if feature == 2 else ns["coverage"] * feature,
            ns["route"] * bool(feature),
            nrows,
            trows,
            ns["mix_" + method] / 96,
            ns["deploy_" + method] / 96,
            *tuning(method, t),
        )


def overhead(env, calls):
    yield (
        "panel",
        "bases",
        "jobs",
        "draws",
        "unique_draws",
        "exterior_draws",
        "updates",
        "online_rows",
        "target_rows",
        "average_pushes",
        "planner_backups",
        "neural_rows",
        "table_rows",
        "policy_rows",
        "probe_backups",
        "seconds",
        "probe_seconds",
        "replay_seconds",
        "score_seconds",
        "fit_seconds",
        "control_seconds",
        "validation_seconds",
    )
    for name, n in b.PANELS.items():
        blind = name in b.BLIND
        jobs = n * 2 * (4 + blind)
        stage = env["stages"].get(name, {})
        width = 96 if blind else 12
        count = calls[name] if blind else stage["models"]
        decisions = jobs * 2 * (157 if name in b.DEV else 7) * width
        require(
            jobs * 2 <= count <= jobs * 14
            and (name not in b.DEV or count == jobs * 14),
            "prediction calls",
        )
        yield (
            name,
            n * 2,
            jobs,
            jobs * 672 * 30,
            n * 2 * 30 * (672 + 336),
            n * 2 * 24192 * (not blind),
            jobs * 672,
            jobs * 672 * 30,
            jobs * 500,
            jobs * 14 * 9,
            jobs * 2 * 108,
            width * count,
            width * jobs * 2 * 3,
            decisions,
            decisions * (not blind),
            env["panels"][name]["seconds"],
            *(stage.get(k, 0.0) for k in ("probes", "replay", "scoring")),
            env["stages"]["tuning"] * (name == "d2"),
            env["control_seconds"] * (name == "d2"),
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
    require(set(panels) == set(b.PANELS), "unexpected panel")
    stages = env["stages"]
    require(
        stages["tuning"] > 0
        and all(
            stages[p][k] > 0
            for p in (*b.DEV, "validation")
            for k in ("models", "scoring", "replay", "probes")
        ),
        "exterior clock",
    )
    for name in b.PANELS:
        views = b.VIEWS if name in b.BLIND else b.VIEWS[:-1]
        groups = {f"{u}_{v}" for u, v in itertools.product(b.TASKS, views)}
        path = folder / f"{name}.bin.gz"
        panel = panels[name]
        require(
            panel["seconds"] > 0
            and set(panel["ns"]) == groups
            and panel["table_bytes"] == panels["a"]["table_bytes"] >= 90 * b.m.CELL.size
            and digest(path) == panel["sha256"],
            "panel metadata",
        )
        expected = list(range(b.PANELS[name] * 2 * len(views)))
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
            require(set(cell) == set(map(str, b.BUDGETS)), "missing budget")
            for row in cell.values():
                require(
                    set(row) == set(b.TIMERS)
                    and all(
                        (
                            v == 0
                            if name in b.DEV
                            and (k == "route" or k.startswith(("mix_", "deploy_")))
                            else v > 0
                        )
                        for k, v in row.items()
                    )
                    and all(row["deploy_" + k] >= row["mix_" + k] for k in POLICIES),
                    "wrong timers",
                )
    return text(payload)


def review(folder, retrained=False, export=None):
    require(folder.is_dir(), "missing blend records")
    files = {x.name for x in folder.iterdir()}
    require(
        files == set(b.FILES),
        f"missing or extra records {sorted(files.symmetric_difference(b.FILES))}",
    )
    require(
        all((folder / k).is_file() and not (folder / k).is_symlink() for k in files),
        "bad record",
    )
    tables = {}
    if not retrained:
        tables["records.sha256"] = b.manifest(folder, b.FILES)
        require(
            export
            or tables["records.sha256"] == (b.HERE / "records.sha256").read_text(),
            "archive mismatch",
        )
    seeds = b.HERE / "seeds.tsv"
    roots = b.roots(seeds)
    env = json.loads((folder / "environment.json").read_text())
    require(
        env["seeds"] == digest(seeds)
        and env["source"] == b.source()
        and env["labels"] == digest(folder / "probes.bin")
        and env["controls"] == digest(folder / "selected.tsv"),
        "source or seed mismatch",
    )
    tables["payload.tsv"] = metadata(folder, env)
    if not export:
        require(
            (b.HERE / "payload.tsv").read_text() == tables["payload.tsv"],
            "changed payload",
        )
    clock = {k: {} for k in (*b.DEV, "validation")}
    plans, development = gate.develop(folder, roots, False, clock)
    tables.update(development)
    tables["selected.tsv"] = gate.lock(plans)
    require(
        (folder / "selected.tsv").read_text() == tables["selected.tsv"],
        "changed controls",
    )
    tables["validation.tsv"] = gate.validate(folder, roots, plans, False, clock)
    require(
        all(
            clock[p]["models"] == env["stages"][p]["models"]
            for p in (*b.DEV, "validation")
        ),
        "wrong exterior calls",
    )
    outcomes, counts, calls = results(folder, roots, plans)
    tables.update(outcomes)
    ledgers = {
        "costs.tsv": text(costs(env["panels"], plans, counts)),
        "panels.tsv": text(overhead(env, calls)),
    }
    if not retrained:
        tables.update(ledgers)
    if export:
        export.mkdir()
    for name, data in tables.items():
        if export:
            with (export / name).open("x") as file:
                file.write(data)
        else:
            require((b.HERE / name).read_text() == data, f"changed summary {name}")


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
    print(f"Blend tables {action} in {time.perf_counter() - start:.3f} seconds.")
