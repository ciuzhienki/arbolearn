"""Rebuild the conditional paired estimates and verify all source and result locks."""

import argparse
import itertools
import json
import math
import random
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import NormalDist, fmean, median, variance

import program as p
from data import decode
from program import EPS, KEY, MODES, choice, digest, m, require, text

N = 1024
TAIL = 0.05 / 11
Z = NormalDist().inv_cdf(1 - TAIL)
HARM = 0.025 - EPS
REFS = ("F", "C", "M", "K", "U")
TESTS = (("both", "F", 0.0005), ("both", "M", 0.0), *((s, "F", -0.001) for s in MODES))


@cache
def upper(k, n=N):
    """Invert the exact lower tail of a binomial count."""
    require(0 <= k <= n and n > 0, "event count")
    if k == n:
        return 1.0
    choose = [math.log(math.comb(n, i)) for i in range(k + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(52):
        x = (lo + hi) / 2
        a, b = math.log(x), math.log1p(-x)
        prob = math.fsum(
            math.exp(log_c + i * a + (n - i) * b) for i, log_c in enumerate(choose)
        )
        if prob > TAIL:
            lo = x
        else:
            hi = x
    return hi


def combine(groups):
    require(len(groups) == 2 and all(len(g) == N for g in groups), "strata")
    point = fmean(map(fmean, groups))
    se = math.sqrt(sum(map(variance, groups)) / N) / 2
    return point, se, point - Z * se


def bootstrap(tests):
    rng = random.Random(1701)
    results = defaultdict(list)
    for _ in range(4096):
        draws = [[rng.getrandbits(10) for _ in range(N)] for _ in m.TASKS]
        for key, groups in tests.items():
            results[key].append(
                fmean(
                    fmean(row[i] for i in ids)
                    for row, ids in zip(groups, draws, strict=True)
                )
            )
    return {
        key: sorted(row)[math.ceil(TAIL * len(row)) - 1] for key, row in results.items()
    }


def gates(deltas):
    tests = {}
    for mode, name, _ in TESTS:
        modes = MODES[:2] if mode == "both" else (mode,)
        strata = []
        for task in m.TASKS:
            groups = [
                deltas[task, v, t, s, name]
                for v, t, s in itertools.product(m.MASKS, m.BUDGETS, modes)
            ]
            strata.append(list(map(fmean, zip(*groups, strict=True))))
        tests[mode, name] = strata
    lower = bootstrap(tests)
    means = [
        ("mode", "ref", "delta", "paired_se", "lower", "bootstrap", "margin", "pass")
    ]
    risks = [("task", "mode", "seeds", "any_severe", "upper", "pass", "reverse")]
    decisions = []
    for mode, name, threshold in TESTS:
        stats = combine(tests[mode, name])
        passed = stats[2] > threshold
        decisions.append(passed)
        means.append((mode, name, *stats, lower[mode, name], threshold, passed))
    for task, mode in itertools.product(m.TASKS, MODES):
        groups = [
            deltas[task, v, t, mode, "F"]
            for v, t in itertools.product(m.MASKS, m.BUDGETS)
        ]
        rows = list(zip(*groups, strict=True))
        require(len(rows) == N, "incomplete clusters")
        count = sum(min(row) <= -HARM for row in rows)
        reverse = sum(max(row) >= HARM for row in rows)
        bound = upper(count)
        decisions.append(bound < 0.01)
        risks.append((task, mode, N, count, bound, bound < 0.01, reverse))
    require(len(decisions) == 11, "wrong family")
    return {
        "means.tsv": text(means),
        "risk.tsv": text(risks),
        "decision.tsv": text(
            [
                ("tests", "passed", "advance"),
                (len(decisions), sum(decisions), all(decisions)),
            ]
        ),
    }


def describe(values, selected, panels):
    data = defaultdict(list)
    details = [
        (
            "panel",
            *KEY,
            "mode",
            "reference",
            "n",
            "A",
            "ref",
            "delta",
            "declines",
            "severe",
            "reverse",
            "worst",
            "panel_id",
            "index",
        )
    ]
    for label, subset in [*((s, (s,)) for s in panels), ("all", panels)]:
        for key, mode, ref in itertools.product(m.KEYS, MODES, REFS):

            def get(name, key=key, mode=mode, subset=subset):
                which = choice(selected, key, mode, name)
                return [x for s in subset for x in values[s][*key, mode, *which]]

            a, b = get("A"), get(ref)
            d = [x - y for x, y in zip(a, b, strict=True)]
            n = p.PANELS[subset[0]]
            require(len(d) == n * len(subset), "incomplete policies")
            j, k = divmod(d.index(min(d)), n)
            details.append(
                (
                    label,
                    *key,
                    mode,
                    ref,
                    len(d),
                    fmean(a),
                    fmean(b),
                    fmean(d),
                    sum(x < -EPS for x in d),
                    sum(x <= -HARM for x in d),
                    sum(x >= HARM for x in d),
                    min(d),
                    subset[j],
                    k,
                )
            )
            if label == "all":
                data[*key, mode, ref] = d
    summary = [("mode", "reference", "delta", "paired_se")]
    for mode, ref in itertools.product(("both", *MODES), REFS):
        modes = MODES[:2] if mode == "both" else (mode,)
        groups = [
            [
                data[task, v, t, s, ref]
                for v, t, s in itertools.product(m.MASKS, m.BUDGETS, modes)
            ]
            for task in m.TASKS
        ]
        score = combine([list(map(fmean, zip(*g, strict=True))) for g in groups])
        summary.append((mode, ref, *score[:2]))
    return {"details.tsv": text(details), "overall.tsv": text(summary), **gates(data)}


def expenses(panel, clocks, costs):
    grouped = defaultdict(list)
    for key, rows in clocks.items():
        if len(key) == 5:
            _, v, _, i, t = key
            grouped[v, i, t].extend(rows)
    for (v, i, t), rows in grouped.items():
        n = len(rows)
        train = [r[0] for r in rows]
        costs.append(
            (
                panel,
                v,
                m.ARMS[i],
                t,
                n,
                n * 30 * v * t,
                n * 30 * t,
                n * 20 * (1 + t // 28),
                n * 30 * 8,
                median(train) / 1e6,
                sum(train) / 1e9,
                sum(sum(r[2::2]) for r in rows) / 1e9,
                sum(sum(r[1::2]) for r in rows) / 1e9,
            )
        )


def inspect(folder):
    require(
        {f.name for f in folder.iterdir()} == set(p.FILES), "missing or extra records"
    )
    info = json.loads((folder / "workflow.json").read_text())
    require(
        info["source"] == p.source() and tuple(info["panels"]) == tuple(p.PANELS),
        "workflow inputs",
    )
    traces = defaultdict(list)
    selected = {}
    blind = {}
    payload = [("panel", "payload", "actions")]
    costs = [
        (
            "panel",
            "visible",
            "memory",
            "updates",
            "fits",
            "labels",
            "online",
            "target",
            "infer",
            "median_ms",
            "train_s",
            "means_s",
            "infer_s",
        )
    ]
    times = [
        (
            "panel",
            "workers",
            "jobs",
            "prepare_s",
            "run_s",
            "check_s",
            "sample_s",
            "mask_s",
        )
    ]
    for panel, root in p.roots().items():
        values, clocks, evidence, actions = decode(folder, panel, root, selected)
        meta = json.loads((folder / (panel + ".json")).read_text())
        stage = info["panels"][panel]
        require(
            meta["binary"] == info["binary"]
            and stage["digest"] == meta["request"]
            and stage["actions"] == actions,
            "workflow replay",
        )
        payload.append((panel, meta["payload"], actions))
        expenses(panel, clocks, costs)
        shared = [
            sum(sum(x) for key, x in clocks.items() if len(key) == 3 and key[1] == v)
            / 1e9
            for v in m.MASKS
        ]
        times.append(
            (
                panel,
                meta["workers"],
                meta["jobs"],
                stage["prepare_s"],
                meta["elapsed_s"],
                stage["check_s"],
                *shared,
            )
        )
        if panel == "development":
            selected, tsv = p.tune(values)
            path = folder / "selected.tsv"
            require(
                path.read_text() == tsv and digest(path) == info["selection"],
                "selection drift",
            )
        elif panel in p.BLIND:
            blind[panel] = values
            for key, x in evidence.items():
                traces[key].extend(x)
    evidence = [
        (
            "task",
            "visible",
            "mode",
            "n",
            "spread",
            "changed28",
            "fraction336",
            "fraction672",
            "before",
            "after28",
            "short336",
            "short672",
        )
    ]
    for key, rows in traces.items():
        require(len(rows) == N, "incomplete diagnostics")
        evidence.append((*key, N, *map(fmean, zip(*rows, strict=True))))
    return {
        "payload.tsv": text(payload),
        "costs.tsv": text(costs),
        "timings.tsv": text(times),
        "evidence.tsv": text(evidence),
        "selected.tsv": tsv,
        **describe(blind, selected, p.BLIND),
    }


def review(folder, retrained=False, freeze=False):
    require(not (freeze and retrained), "cannot freeze replay")
    lock = p.HERE / "records.sha256"
    if not freeze:
        require(lock.is_file(), "missing archive manifest")
    if not freeze and not retrained:
        require(lock.read_text() == p.manifest(folder, p.FILES), "archive mismatch")
    outputs = inspect(folder)
    if freeze:
        with lock.open("x") as f:
            f.write(p.manifest(folder, p.FILES))
    for name, content in outputs.items():
        path = p.HERE / name
        if freeze:
            with path.open("x") as f:
                f.write(content)
        if retrained and name == "costs.tsv":

            def counts(s):
                return [row.split("\t")[:9] for row in s.splitlines()]

            require(counts(path.read_text()) == counts(content), "work counts")
        elif not retrained or name != "timings.tsv":
            require(path.read_text() == content, f"stale {name}")
    print(outputs["decision.tsv"], end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    review(args.records, args.retrained, args.freeze)
