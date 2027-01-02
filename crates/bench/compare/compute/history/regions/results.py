# usage: results.py --records DIR [--retrained] [--export DIR]
"""Check every record, reconstruct controls, and score the held-out region offline."""

import argparse
import gzip
import hashlib
import json
import math
import statistics as st
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import experiment as e
from data import BUDGETS, text
from experiment import FIXED, MIDPOINTS, digest, oracle, require
from stats import SCALE, resampled, sides
from verify import clusters, severe

ALPHA = 0.025 / 40
Z = st.NormalDist().inv_cdf(1 - ALPHA)
DRAWS = 131072


@cache
def reference(task):
    values = [0.0] * 98
    rows = []
    laws = e.laws(task, MIDPOINTS)
    for i in reversed(range(96)):
        j = i // 2 * 2 + 2
        discount = 0.95 if i % 6 < 4 else 0.0
        outcomes = [
            (r + p * b, discount * (1 - p), discount * p)
            for p, r, b in laws[3 * i : 3 * i + 3]
        ]
        q = [r + low * values[j] + high * values[j + 1] for r, low, high in outcomes]
        values[i] = max(q)
        signs = tuple(
            oracle.orientation(q[a] - q[b]) for a, b in ((0, 1), (0, 2), (1, 2))
        )
        rows.append(
            (
                i,
                3 * i,
                j,
                outcomes,
                tuple(max(q) - v for v in q),
                signs,
                oracle.best(*q)[1],
            )
        )
    return rows


def score(task, scores):
    result = oracle.score(scores, reference(task))
    laws = e.laws(task, MIDPOINTS)
    # Verify the backward recursion by propagating occupancy from all starts.
    mass = [1.0] * 96
    total = 0.0
    for i, a in enumerate(result.actions):
        p, r, b = laws[3 * i + a]
        total += mass[i] * (r + p * b)
        if i % 6 < 4:
            j = i + 2 - i % 2
            mass[j] += 0.95 * mass[i] * (1 - p)
            mass[j + 1] += 0.95 * mass[i] * p
    require(abs(total / 96 - result.value) < 1e-12, "forward return")
    starts = oracle.start_values(result.actions, reference(task))
    return (*result[:6], st.fmean(starts[::6] + starts[1::6]), e.tie_count(scores))


@cache
def upper(k, n):
    if k == n:
        return 1.0
    low, high = k / n, 1.0
    initial = math.log(math.comb(n, k))
    for _ in range(54):
        p = (low + high) / 2
        if p == 1:
            break
        cdf = term = math.exp(initial + k * math.log(p) + (n - k) * math.log1p(-p))
        for j in range(k, 0, -1):
            term *= j * (1 - p) / (p * (n - j + 1))
            cdf += term
            if term < 1e-18:
                break
        if cdf > ALPHA:
            low = p
        else:
            high = p
    return high


def decide(lo, hi, a, b, fwd, rev):
    if lo > 0.0005 and min(a, b) > 0:
        return "gain" if fwd < 0.01 else "forward_risk"
    if hi < -0.0005 and max(a, b) < 0:
        return "loss" if rev < 0.01 else "reverse_risk"
    if lo > -0.0005 and hi < 0.0005 and max(fwd, rev) < 0.01:
        return "parity"
    return "open"


def contrasts(pairs):
    require(len(pairs) == 20, "missing comparisons")
    means = [clusters(v) for v in pairs.values()]
    # Use the inverse empirical CDF at the two adjusted probabilities.
    tail = math.ceil(DRAWS * ALPHA) - 1
    yield [
        "task",
        "budget",
        "control",
        "wins",
        "ties",
        "losses",
        "minimum",
        "maximum",
        "severe",
        "reverse",
        "severe_pairs",
        "reverse_pairs",
        "unit",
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
    ]
    for (key, d), m, s in zip(
        pairs.items(), means, resampled(means, DRAWS, 9751), strict=True
    ):
        s.sort()
        center = st.fmean(m)
        a, b = st.fmean(m[:512]), st.fmean(m[512:])
        radius = Z * st.stdev(m) / math.sqrt(len(m))
        low, high = center - radius, center + radius
        left, right = s[tail] / (1024 * SCALE), s[-tail - 1] / (1024 * SCALE)
        fwd = severe(d)
        rev = severe([-x for x in d])
        exchange = key[-1] == "exchange"
        l, r = (upper(x[exchange], 1024 if exchange else 2048) for x in (fwd, rev))
        verdict = decide(min(low, left), max(high, right), a, b, l, r)
        yield (
            *key,
            *sides(d),
            fwd[1],
            rev[1],
            "pair" if exchange else "fit",
            l,
            r,
            center,
            a,
            b,
            low,
            high,
            left,
            right,
            verdict,
        )


def paired(after, before):
    return [
        0.0 if abs(a[0] - b[0]) <= 1e-10 else a[0] - b[0]
        for a, b in zip(after, before, strict=True)
    ]


def evaluate(folder, roots, controls):
    fits = defaultdict(list)
    for name in e.study.PANELS:
        for job, t, (selected, true, estimates, ties, scores) in e.read(
            folder, name, roots[name], controls
        ):
            results = [score(job.task, v) for v in scores]
            bias = [a - b for a, b in zip(estimates, true, strict=True)]
            fits[job.task, t].append((job.seeds[2] & 1, selected, bias, ties, results))
    matrix = [
        [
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
            "stage_zero",
            "action_ties",
        ]
    ]
    selection = [
        (
            "task",
            "budget",
            *FIXED,
            "right",
            "chosen_bias",
            "fixed_bias",
            "train_ties",
            "selected_ties",
        )
    ]
    support = [["task", "budget", "support", "pairs", "mean_exchange"]]
    cases = [["task", "budget", "control", "panel", "index", "selected", "loss"]]
    pairs = {}
    for key, rows in fits.items():
        require(len(rows) == 2048, "missing fits")
        fixed = controls[BUDGETS.index(key[1])]
        sides_, indices, biases, ties, scores = zip(*rows, strict=True)
        freq = Counter(indices)
        selection.append(
            (
                *key,
                *(freq[i] for i in range(7)),
                sum(sides_),
                st.fmean(b[k] for b, k in zip(biases, indices, strict=True)),
                st.fmean(b[fixed] for b in biases),
                sum(map(sum, ties)),
                sum(row[k] for row, k in zip(ties, indices, strict=True)),
            )
        )
        groups = {
            name: [s[i] for s in scores]
            for i, name in enumerate((*FIXED, "local", "quadratic"))
        }
        groups["select"] = [s[i] for s, i in zip(scores, indices, strict=True)]
        groups["exchange"] = [s[indices[i ^ 1]] for i, s in enumerate(scores)]
        for method, obs in groups.items():
            columns = list(zip(*obs, strict=True))
            matrix.append(
                (*key, method, len(obs), *map(st.fmean, columns[:-1]), sum(columns[-1]))
            )
        for method in ("fixed", "uniform", "exchange", "local", "quadratic"):
            ref = groups[FIXED[fixed] if method == "fixed" else method]
            delta = paired(groups["select"], ref)
            pairs[*key, method] = delta
            i = delta.index(min(delta))
            cases.append(
                (
                    *key,
                    method,
                    e.study.PANELS[i // 1024],
                    i % 1024,
                    FIXED[indices[i]],
                    delta[i],
                )
            )
        changes = clusters(pairs[*key, "exchange"])
        for same in (True, False):
            v = [
                x
                for j, x in enumerate(changes)
                if (sides_[2 * j] == sides_[2 * j + 1]) == same
            ]
            support.append(
                (
                    *key,
                    "same" if same else "different",
                    len(v),
                    st.fmean(v) if v else "",
                )
            )
    return {
        "matrix.tsv": text(matrix),
        "selection.tsv": text(selection),
        "cases.tsv": text(cases),
        "exchange.tsv": text(support),
        "contrasts.tsv": text(contrasts(pairs)),
    }


def costs(panels, controls):
    yield [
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
        "average_ns",
        "choice_ns",
        "plan_ns",
        "infer_ns_per_state",
    ]
    model = e.data.MODEL.size
    for task in e.TASKS:
        for t, fixed in zip(BUDGETS, controls, strict=True):
            groups = [panels[p]["ns"][task][str(t)] for p in e.study.PANELS]
            ns = {k: sum(row[k] for row in groups) / 2048 for k in e.TIMERS}
            size = panels["a"]["table_bytes"]
            for method in ("fixed", "uniform", "select", "local", "quadratic"):
                select = method == "select"
                quad = method == "quadratic"
                net = method not in ("local", "quadratic")
                build = select or not net
                rule = FIXED[fixed] if method == "fixed" else "uniform"
                deployed = model if net else (54 if quad else 36) * 8
                rules = FIXED if select else (rule,) if net else ()
                state = (
                    net * 4 * model
                    + 90 * 8
                    + build * size
                    + len(rules) * model
                    + quad * deployed
                )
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
                    sum(ns[f"average_{r}"] for r in rules),
                    ns["choice"] * select,
                    ns["plan"] * (not net) + ns["regress"] * quad,
                    ns[method if build else f"infer_{rule}"] / 96,
                )


def overhead(env):
    yield (
        "panel",
        "fits",
        "updates",
        "draws",
        "probe_rows",
        "offline_neural_rows",
        "seconds",
        "control_seconds",
    )
    for p, n in e.PANELS.items():
        blind = p in e.study.PANELS
        fits = n * (2 if blind else 1)
        yield (
            p,
            fits,
            672 * fits,
            60480 * fits,
            420 * fits,
            2 * 7 * 96 * fits * blind,
            env["panels"][p]["seconds"],
            env["control_seconds"] if p == "development" else 0,
        )


def report(folder, retrained=False, export=None):
    missing = [f for f in e.FILES if not (folder / f).is_file()]
    require(not missing, f"missing region records {missing}")
    output = {}
    if not retrained:
        output["records.sha256"] = e.manifest(folder, e.FILES)
        if not export:
            require(
                output["records.sha256"] == (e.HERE / "records.sha256").read_text(),
                "wrong archive",
            )
    seeds = e.HERE / "seeds.tsv"
    roots = e.roots(seeds)
    env = json.loads((folder / "environment.json").read_text())
    require(
        env["source_sha256"] == e.fingerprint()
        and env["seeds_sha256"] == digest(seeds)
        and env["fixed_sha256"] == digest(folder / "selected.tsv"),
        "input mismatch",
    )
    require(
        all(
            env[k]
            for k in [
                "arch",
                "processor",
                "compiler",
                "python",
                "system",
                "flags",
                "synchronization",
                "contention",
            ]
        )
        and env["jobs"] == e.WORKERS
        and env["control_seconds"] > 0,
        "missing environment",
    )
    payload = [("panel", "bytes", "sha256")]
    panels = env["panels"]
    for name in e.PANELS:
        info = panels[name]
        path = folder / f"{name}.bin.gz"
        require(
            digest(path) == info["sha256"]
            and info["seconds"] > 0
            and 900 <= info["table_bytes"] <= 1440
            and info["table_bytes"] == panels["a"]["table_bytes"],
            "panel metadata",
        )
        blind = name in e.study.PANELS
        require(
            set(info["ns"]) == set(e.TASKS if blind else e.TASKS[:1]), "panel tasks"
        )
        for group in info["ns"].values():
            for t in e.records.BUDGETS:
                row = group[str(t)]
                require(
                    set(row) == set(e.TIMERS)
                    and min(row.values()) >= 0
                    and row["train"] > 0,
                    "worker timers",
                )
                if not blind:
                    require(
                        all(row[k] == 0 for k in (*e.TIMERS[4:9], *e.TIMERS[16:])),
                        "unexpected calibration inference",
                    )
        raw = gzip.decompress(path.read_bytes())
        require(
            hashlib.sha256(raw).hexdigest() == info["payload_sha256"], "changed payload"
        )
        payload.append((name, len(raw), info["payload_sha256"]))
    output["payload.tsv"] = text(payload)
    controls, output["development.tsv"] = e.calibrate(
        folder, "development", roots["development"]
    )
    output["selected.tsv"] = e.lock(controls)
    require(
        output["selected.tsv"] == (folder / "selected.tsv").read_text(),
        "changed controls",
    )
    _, output["validation.tsv"] = e.calibrate(
        folder, "validation", roots["validation"], controls
    )
    if not retrained:
        output["costs.tsv"] = text(costs(panels, controls))
        output["panels.tsv"] = text(overhead(env))
    output.update(evaluate(folder, roots, controls))
    for name, contents in output.items():
        if export:
            export.mkdir(exist_ok=True)
            with (export / name).open("x") as f:
                f.write(contents)
        else:
            require((e.HERE / name).read_text() == contents, f"changed summary {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        usage="results.py --records DIR [--retrained] [--export DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    try:
        report(args.records, args.retrained, args.export)
    except (ValueError, OSError, EOFError, KeyError) as exc:
        parser.error(str(exc))
    print("Region summaries exported." if args.export else "Region summaries verified.")
