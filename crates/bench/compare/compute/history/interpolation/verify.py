# usage: verify.py --records DIR [--retrained] [--export DIR]
"""Inspect every replay table and reproduce paired tests without model fitting."""

import argparse
import gzip
import hashlib
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import study
from screen import FIXED, HERE, data, digest, manifest, oracle, require
from stats import SCALE, resampled, sides

ALPHA = 0.025 / 32
Z = st.NormalDist().inv_cdf(1 - ALPHA)
DRAWS = 131072


def clusters(delta):
    return [(a + b) / 2 for a, b in zip(delta[::2], delta[1::2], strict=True)]


def severe(delta):
    losses = [x <= -0.025 for x in delta]
    return sum(losses), sum(
        a or b for a, b in zip(losses[::2], losses[1::2], strict=True)
    )


def upper(k, n):
    """Invert the binomial tail in log space for the declared number of comparisons."""
    if k == n:
        return 1.0
    logs = [math.log(math.comb(n, j)) for j in range(k + 1)]
    low, high = k / n, 1.0
    for _ in range(54):
        p = (low + high) / 2
        if p == 1:
            break
        a, b = math.log(p), math.log1p(-p)
        cdf = math.fsum(math.exp(x + i * a + (n - i) * b) for i, x in enumerate(logs))
        if cdf > ALPHA:
            low = p
        else:
            high = p
    return high


def decide(means, boot, forward, reverse):
    a, b = st.fmean(means[:512]), st.fmean(means[512:])
    m = st.fmean(means)
    radius = Z * st.stdev(means) / math.sqrt(len(means))
    lower = min(m - radius, boot[0])
    bound = max(m + radius, boot[1])
    if lower > 0.0005 and min(a, b) > 0:
        verdict = "gain" if forward < 0.01 else "forward_risk"
    elif bound < -0.0005 and max(a, b) < 0:
        verdict = "loss" if reverse < 0.01 else "reverse_risk"
    elif lower > -0.0005 and bound < 0.0005 and max(forward, reverse) < 0.01:
        verdict = "parity"
    else:
        verdict = "open"
    return m, a, b, m - radius, m + radius, *boot, verdict


def contrasts(comparisons):
    require(len(comparisons) == 16, "contrast family")
    grouped = [clusters(d) for d in comparisons.values()]
    samples = resampled(grouped, DRAWS, 7416)
    tail = int(DRAWS * ALPHA)
    yield (
        "task",
        "budget",
        "reference",
        "wins",
        "ties",
        "losses",
        "minimum",
        "maximum",
        "severe",
        "severe_clusters",
        "reverse",
        "reverse_clusters",
        "risk_unit",
        "forward_upper",
        "reverse_upper",
        "mean",
        "a",
        "b",
        "normal_low",
        "normal_high",
        "boot_low",
        "boot_high",
        "verdict",
    )
    for (key, delta), means, draws in zip(
        comparisons.items(), grouped, samples, strict=True
    ):
        draws.sort()
        limits = (
            draws[tail] / (1024 * SCALE),
            draws[-tail - 1] / (1024 * SCALE),
        )
        forward, reverse = severe(delta), severe([-x for x in delta])
        swap = key[-1] == "swapped"
        bounds = [upper(x[swap], 1024 if swap else 2048) for x in (forward, reverse)]
        yield (
            *key,
            *sides(delta)[:5],
            *forward,
            *reverse,
            ("cluster" if swap else "fit"),
            *bounds,
            *decide(means, limits, *bounds),
        )


def differences(after, before):
    return [
        0.0 if abs(x.value - y.value) <= 1e-10 else x.value - y.value
        for x, y in zip(after, before, strict=True)
    ]


def swap(fits):
    return [s[fits[j ^ 1][0]] for j, (_, s) in enumerate(fits)]


def costs(env):
    """Mean component times per fit. Keep the two nested budgets separate."""
    yield (
        "task",
        "budget",
        "method",
        "draws",
        "updates",
        "online_rows",
        "target_rows",
        "probe_rows",
        "backups",
        "fit_bytes",
        "inference_bytes",
        "sample_ns",
        "train_ns",
        "build_ns",
        "averages_ns",
        "choice_ns",
        "plan_ns",
        "infer_ns_per_state",
    )
    control = study.controls()
    model = data.MODEL.size
    table = env["table_bytes"]
    require(900 <= table <= 1440, "sample table layout")
    for task in study.panel.SOURCES:
        for t in study.records.BUDGETS:
            groups = [env["panels"][p]["ns"][task][str(t)] for p in study.PANELS]
            for g in groups:
                require(
                    g.keys() == set(study.TIMERS)
                    and all(type(x) is int and x >= 0 for x in g.values())
                    and g["train"] > 0,
                    "invalid timing",
                )
            ns = {k: sum(g[k] for g in groups) / 2048 for k in study.TIMERS}
            for method in ("fixed", "uniform", "select", "table"):
                average = FIXED[control[task, t]] if method == "fixed" else "uniform"
                net = method != "table"
                select = method == "select"
                build = select or not net
                rules = FIXED if select else (average,) if net else ()
                deployed = model if net else study.Q.size
                state = (4 * model + study.Q.size) * net + table * build
                state += len(rules) * model if net else deployed
                yield (
                    task,
                    t,
                    method,
                    90 * t,
                    t * net,
                    30 * t * net,
                    20 * (1 + t // 28) * net,
                    210 * select,
                    210 * select + 90 * (not net),
                    state,
                    deployed,
                    ns["sample"],
                    ns["train"] * net,
                    ns["build"] * build,
                    sum(ns[f"average_{x}"] for x in rules),
                    ns["choice"] * select,
                    ns["plan"] * (not net),
                    ns[method if build else f"infer_{average}"] / 24,
                )


def evaluate(folder, roots):
    choices = study.controls()
    groups = defaultdict(list)
    for key, fit in study.observations(folder, roots, choices):
        groups[key].append(fit)
    comparisons = {}
    matrix = [
        (
            "task",
            "budget",
            "method",
            "n",
            "return",
            "regret",
            "agreement",
            "optimal",
            "near",
            "gap_mae",
            "optimal_return_gap",
        )
    ]
    selection = [("task", "budget", *FIXED)]
    failures = [("task", "budget", "reference", "panel", "index", "loss", "selected")]
    paired = {}
    for (task, budget), fits in groups.items():
        require(len(fits) == 2048, "incomplete paired comparison")
        key = task, budget
        freq = Counter(i for i, _ in fits)
        selection.append((*key, *(freq[j] for j in range(7))))
        results = {
            k: [scores[j] for _, scores in fits]
            for j, k in enumerate((*FIXED, "table"))
        }
        results["select"] = [s[i] for i, s in fits]
        results["swapped"] = swap(fits)
        fixed = results[FIXED[choices[key]]]
        paired[key] = (results["select"], fixed)
        rows = oracle.table(task, "inside")
        optimal = bytes(min(range(3), key=r[4].__getitem__) for r in reversed(rows))
        ceiling = st.fmean(oracle.start_values(optimal, rows))
        for method, obs in results.items():
            means = [st.fmean(x[j] for x in obs) for j in range(6)]
            matrix.append((*key, method, len(obs), *means, ceiling - means[0]))
        for name in ("fixed", "uniform", "swapped", "table"):
            ref = fixed if name == "fixed" else results[name]
            delta = differences(results["select"], ref)
            comparisons[*key, name] = delta
            i = delta.index(min(delta))
            failures.append(
                (
                    *key,
                    name,
                    study.PANELS[i // 1024],
                    i % 1024,
                    delta[i],
                    FIXED[fits[i][0]],
                )
            )
    short = [
        (
            "task",
            "mean",
            "se",
            "wins",
            "ties",
            "losses",
            "minimum",
            "maximum",
            "severe",
            "reverse",
        )
    ]
    for task in study.panel.SOURCES:
        delta = differences(paired[task, 336][0], paired[task, 672][1])
        short.append(
            (task, st.fmean(delta), st.stdev(clusters(delta)) / 32, *sides(delta))
        )
    return {
        "matrix.tsv": data.text(matrix),
        "selection.tsv": data.text(selection),
        "cases.tsv": data.text(failures),
        "budget.tsv": data.text(short),
        "contrasts.tsv": data.text(contrasts(comparisons)),
    }


def report(folder, retrained=False, export=None):
    missing = [f for f in study.FILES if not (folder / f).is_file()]
    require(not missing, f"missing interpolation records {missing}")
    tables = {}
    if not retrained:
        tables["records.sha256"] = manifest(folder, study.FILES)
        if export is None:
            require(
                tables["records.sha256"] == (HERE / "records.sha256").read_text(),
                "wrong archive",
            )
    env = json.loads((folder / "environment.json").read_text())
    seeds = HERE / "seeds.tsv"
    require(
        env["source_sha256"] == study.fingerprint()
        and env["seeds_sha256"] == digest(seeds),
        "inputs changed",
    )
    require(
        all(
            env[k]
            for k in (
                "arch",
                "processor",
                "compiler",
                "python",
                "system",
                "flags",
                "synchronization",
                "contention",
            )
        )
        and env["jobs"] == 1,
        "missing environment",
    )
    payload = [("panel", "bytes", "sha256")]
    for p in study.PANELS:
        path = folder / f"{p}.bin.gz"
        info = env["panels"][p]
        require(
            digest(path) == info["sha256"] and info["seconds"] > 0,
            "invalid metadata",
        )
        raw = gzip.decompress(path.read_bytes())
        require(
            hashlib.sha256(raw).hexdigest() == info["payload_sha256"], "changed payload"
        )
        payload.append((p, len(raw), info["payload_sha256"]))
    tables["payload.tsv"] = data.text(payload)
    timing = data.text(costs(env))
    if not retrained:
        tables["costs.tsv"] = timing
    tables.update(evaluate(folder, study.roots(seeds)))
    for name, contents in tables.items():
        if export:
            export.mkdir(exist_ok=True)
            with (export / name).open("x") as out:
                out.write(contents)
        else:
            require((HERE / name).read_text() == contents, f"changed summary {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        usage="verify.py --records DIR [--retrained] [--export DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    try:
        report(args.records, args.retrained, args.export)
    except (ValueError, KeyError, OSError, EOFError) as exc:
        parser.error(str(exc))
    print(
        "Interpolation tables exported."
        if args.export
        else "All interpolation tables verified."
    )
