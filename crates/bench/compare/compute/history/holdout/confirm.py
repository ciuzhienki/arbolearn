# usage: confirm.py --records DIR [--retrained] [--export DIR]
"""Reconstruct reserved and reused choices before evaluating policies in the missing region."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import statistics as st
import time
from collections import Counter, defaultdict
from functools import cache, lru_cache
from pathlib import Path

import design as d
import results as prior
import stats
from data import text
from design import FIXED, METHODS, digest, e, require

DRAWS = 131072
ALL = (*METHODS, "fixed", "uniform", "full_fixed", "full_uniform", "local", "quadratic")


@cache
def span(task):
    laws = e.laws(task, (0.0, 0.25, 0.75, 1.0))

    def extreme(reduce):
        v = [0.0] * 26
        for i in reversed(range(24)):
            j = i // 2 * 2 + 2
            g = 0.95 if i % 6 < 4 else 0.0
            v[i] = reduce(
                r + p * b + g * ((1 - p) * v[j] + p * v[j + 1])
                for p, r, b in laws[i * 3 : i * 3 + 3]
            )
        return st.fmean(v[:24])

    return extreme(max) - extreme(min)


@lru_cache(maxsize=32768)
def evaluate(task, actions):
    rows = prior.reference(task)
    starts = e.oracle.start_values(actions, rows)
    missed = [r[4][actions[r[0]]] for r in rows]
    total = 0.0
    mass = [1.0] * 96
    laws = e.laws(task, e.MIDPOINTS)
    for i, a in enumerate(actions):
        p, r, b = laws[3 * i + a]
        total += mass[i] * (r + p * b)
        if i % 6 < 4:
            j = i + 2 - i % 2
            mass[j] += 0.95 * mass[i] * (1 - p)
            mass[j + 1] += 0.95 * mass[i] * p
    require(abs(total / 96 - st.fmean(starts)) < 1e-12, "forward return")
    return (
        st.fmean(starts),
        st.fmean(starts[::6] + starts[1::6]),
        st.fmean(missed),
        st.fmean(m <= 1e-10 for m in missed),
    )


def ranking(truth, estimates, winner, fixed):
    matches = pairs = 0
    for i, j in itertools.combinations(range(len(truth)), 2):
        true = e.oracle.orientation(truth[i] - truth[j])
        if true:
            sign = e.oracle.orientation(estimates[i] - estimates[j])
            pairs += 1
            matches += 0.5 if not sign else true == sign
    return (
        truth[winner],
        truth[fixed],
        estimates[winner] - truth[winner],
        estimates[fixed] - truth[fixed],
        max(truth) - truth[winner] <= 1e-10,
        matches,
        pairs,
    )


def diagnostic(groups, controls):
    yield (
        "task",
        "budget",
        "method",
        "n",
        "truth",
        "fixed_truth",
        "bias",
        "fixed_bias",
        "best_hit",
        "agreement",
        "eligible",
        "train_ties",
        "test_ties",
        *FIXED,
    )
    for key, rows in groups.items():
        for j, name in enumerate(METHODS):
            end = int(j == 3)
            values = []
            count = Counter()
            ties = [0, 0]
            for row in rows:
                choice = row.choices[j]
                count[choice] += 1
                values.append(
                    ranking(
                        row.truth[end], row.estimates[j], choice, controls[key][end]
                    )
                )
                for k, z in enumerate(row.ties[end]):
                    ties[k] += z[choice]
            *metrics, matches, pairs = zip(*values, strict=True)
            n = sum(pairs)
            yield (
                *key,
                name,
                len(rows),
                *map(st.fmean, metrics),
                sum(matches) / n if n else "",
                n,
                ties[0],
                ties[1] if rows[0].job.blind else "",
                *(count[i] for i in range(7)),
            )


def decisions(row, fixed):
    reduced, full = row.test
    h, m, p, f = row.choices
    policies = (
        reduced[h],
        reduced[m],
        reduced[p],
        full[f],
        reduced[fixed[0]],
        reduced[0],
        full[fixed[1]],
        full[0],
        *row.tables,
    )
    return tuple(evaluate(row.job.task, a) for a in policies)


def contrasts(pairs):
    require(
        len(pairs) == 36 and all(len(x) == 2048 for x in pairs.values()),
        "invalid family",
    )
    yield (
        "task",
        "budget",
        "control",
        "n",
        "mean",
        "a",
        "b",
        "normal_low",
        "normal_high",
        "boot_low",
        "boot_high",
        "wins",
        "ties",
        "losses",
        "minimum",
        "maximum",
        "severe",
        "reverse",
        "risk",
        "reverse_risk",
        "verdict",
        "scaled_margin",
        "scaled_losses",
    )
    tail = math.ceil(stats.ALPHA * DRAWS) - 1
    for (key, delta), draws in zip(
        pairs.items(), stats.resampled(list(pairs.values()), DRAWS, 8417), strict=True
    ):
        draws.sort()
        limits = tuple(draws[i] / (len(delta) * stats.SCALE) for i in (tail, -tail - 1))
        margin = span(key[0]) * 0.025
        yield (
            *key,
            *stats.verdict(delta, limits),
            margin,
            sum(x <= -margin for x in delta),
        )


def summarize(groups, controls):
    pairs = {}
    matrix = [("task", "budget", "method", "return", "stage_zero", "regret", "optimal")]
    cases = [("task", "budget", "control", "panel", "index", "choice", "change")]
    balance = [("task", "budget", "control", "choice_gain", "training_change", "net")]
    for key, rows in groups.items():
        results = zip(*(decisions(row, controls[key]) for row in rows), strict=True)
        values = {}
        for method, scores in zip(ALL, results, strict=True):
            columns = list(zip(*scores, strict=True))
            matrix.append((*key, method, *map(st.fmean, columns)))
            values[method] = columns[0]
            if method == "holdout":
                continue
            delta = [
                0.0 if abs(a - b) <= 1e-10 else a - b
                for a, b in zip(values["holdout"], values[method], strict=True)
            ]
            pairs[*key, method] = delta
            i = delta.index(min(delta))
            cases.append(
                (
                    *key,
                    method,
                    e.study.PANELS[i // 1024],
                    i % 1024,
                    FIXED[rows[i].choices[0]],
                    delta[i],
                )
            )
        for name in ("fixed", "reuse"):
            reduced = st.fmean(values[name])
            extended = st.fmean(values[f"full_{name}"])
            candidate = st.fmean(values["holdout"])
            balance.append(
                (
                    *key,
                    name,
                    candidate - reduced,
                    reduced - extended,
                    candidate - extended,
                )
            )
    return {
        "matrix.tsv": text(matrix),
        "cases.tsv": text(cases),
        "balance.tsv": text(balance),
        "ranking.tsv": text(diagnostic(groups, controls)),
        "contrasts.tsv": text(contrasts(pairs)),
    }


def costs(panels, controls):
    yield (
        "task",
        "budget",
        "method",
        "matched_draws",
        "standalone_draws",
        "training_draws",
        "reserved_draws",
        "ranking_draws",
        "updates",
        "online_rows",
        "target_rows",
        "probe_rows",
        "backups",
        "fit_bytes",
        "deploy_bytes",
        "sample_ns",
        "train_ns",
        "build_ns",
        "average_ns",
        "select_ns",
        "plan_ns",
        "infer_ns_per_state",
    )
    model = e.data.MODEL.size
    for (task, t), fixed in controls.items():
        rows = [panels[p]["ns"][task][str(t)] for p in e.study.PANELS]
        ns = {k: sum(row[k] for row in rows) / 2048 for k in d.TIMERS}
        for name in ALL:
            full = name.startswith("full_")
            neural = name not in ("local", "quadratic")
            select = name in METHODS
            reserve = name == "holdout"
            all_data = full or reserve or not neural
            n = (t if full else 3 * t // 4) * neural
            count = t // 4 if name in ("holdout", "matched") else n * select
            end = "full" if full else "reduced"
            rule = FIXED[fixed[full]] if "fixed" in name else "uniform"
            averages = FIXED if select else (rule,) if neural else ()
            build = 0.0
            if select or not neural:
                if reserve:
                    build = ns["build_v"]
                elif name == "matched":
                    build = ns["build_subset"]
                else:
                    build = ns["build_x"] + (ns["build_v"] + ns["merge"]) * all_data
            deploy = model if neural else 8 * (36 if name == "local" else 54)
            size = neural * 4 * model + 90 * 8 + model * len(averages)
            size += (select or not neural) * panels["a"]["table_bytes"] + (
                name == "quadratic"
            ) * deploy
            size += select * (7 * 30 + 7 * 8 + 30 * 8) + (not neural) * 30 * 8
            inference = (
                f"chosen_{name}"
                if select
                else f"{end}_infer_{rule}"
                if neural
                else name
            )
            yield (
                task,
                t,
                name,
                90 * t,
                90 * (t if all_data else n),
                90 * n,
                90 * (t // 4) * reserve,
                90 * count,
                n,
                30 * n,
                20 * (1 + n // 28) * neural,
                210 * select,
                210 * select + 90 * (not neural),
                size,
                deploy,
                ns["x"] + all_data * ns["v"],
                ns["train"] * neural + ns["extension"] * full,
                build,
                sum(ns[f"{end}_average_{k}"] for k in averages),
                ns[f"{end}_probe"] + ns[name] if select else 0.0,
                ns["plan"] * (not neural) + ns["regress"] * (name == "quadratic"),
                ns[inference] / 96,
            )


def overhead(env):
    yield (
        "panel",
        "jobs",
        "draws",
        "updates",
        "online_rows",
        "target_rows",
        "probe_rows",
        "rank_backups",
        "offline_neural_rows",
        "offline_table_rows",
        "clones",
        "clone_ns",
        "cached_bytes",
        "seconds",
        "control_seconds",
    )
    for name, n in d.PANELS.items():
        info = env["panels"][name]
        jobs = n * 2
        blind = name in e.study.PANELS
        copies = sum(t["copy"] for cell in info["ns"].values() for t in cell.values())
        yield (
            name,
            jobs,
            jobs * 672 * 90,
            jobs * 756,
            jobs * 756 * 30,
            jobs * 560,
            jobs * 4 * 210,
            jobs * 8 * 210,
            jobs * 4 * 7 * 96 * blind,
            jobs * 4 * 96 * blind,
            jobs * 2,
            copies,
            168 * info["batch_bytes"],
            info["seconds"],
            env["control_seconds"] if name == "development" else 0,
        )


def review(folder, retrained=False, export=None):
    missing = [name for name in e.FILES if not (folder / name).is_file()]
    require(not missing, f"missing holdout records {missing}")
    tables = {}
    if not retrained:
        tables["records.sha256"] = d.manifest(folder, e.FILES)
        if not export:
            require(
                tables["records.sha256"] == (d.HERE / "records.sha256").read_text(),
                "wrong archive",
            )
    seeds = d.HERE / "seeds.tsv"
    roots = d.roots(seeds)
    env = json.loads((folder / "environment.json").read_text())
    require(
        env["source_sha256"] == d.source()
        and env["seeds_sha256"] == digest(seeds)
        and env["fixed_sha256"] == digest(folder / "selected.tsv"),
        "input mismatch",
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
                "contention",
                "synchronization",
            )
        )
        and env["jobs"] == e.WORKERS
        and env["control_seconds"] > 0,
        "environment",
    )
    panels = env["panels"]
    require(set(panels) == set(d.PANELS), "unexpected panels")
    payload = [("panel", "bytes", "sha256")]
    for p in d.PANELS:
        info = panels[p]
        path = folder / f"{p}.bin.gz"
        require(
            info["seconds"] > 0
            and info["table_bytes"] >= 900
            and info["batch_bytes"] > 0
            and all(info[k] == panels["a"][k] for k in ("table_bytes", "batch_bytes"))
            and digest(path) == info["sha256"],
            "panel metadata",
        )
        raw = gzip.decompress(path.read_bytes())
        require(
            hashlib.sha256(raw).hexdigest() == info["payload_sha256"],
            "payload checksum",
        )
        payload.append((p, len(raw), info["payload_sha256"]))
        for task, t in itertools.product(d.TASKS, d.BUDGETS):
            row = info["ns"][task][str(t)]
            require(
                set(row) == set(d.TIMERS)
                and min(row.values()) >= 0
                and row["train"] > 0,
                "timer coverage",
            )
            if p not in e.study.PANELS:
                require(
                    not any(
                        v
                        for k, v in row.items()
                        if "infer" in k
                        or "chosen" in k
                        or k in ("local", "quadratic", "plan", "regress")
                    ),
                    "unexpected inference",
                )
    tables["payload.tsv"] = text(payload)
    controls, tables["development.tsv"] = d.develop(folder, roots["development"])
    tables["selected.tsv"] = d.lock(controls)
    require(
        tables["selected.tsv"] == (folder / "selected.tsv").read_text(),
        "changed control choices",
    )
    if not retrained:
        tables["costs.tsv"] = text(costs(panels, controls))
        tables["panels.tsv"] = text(overhead(env))
    for names in (("validation",), e.study.PANELS):
        groups = defaultdict(list)
        for name in names:
            for row in d.read(folder, name, roots[name], controls):
                groups[row.job.task, row.t].append(row)
        if names == ("validation",):
            tables["validation.tsv"] = text(diagnostic(groups, controls))
        else:
            tables.update(summarize(groups, controls))
    for name, contents in tables.items():
        if export:
            export.mkdir(exist_ok=True)
            with (export / name).open("x") as file:
                file.write(contents)
        else:
            require((d.HERE / name).read_text() == contents, f"changed summary {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        usage="confirm.py --records DIR [--retrained] [--export DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    try:
        review(args.records, args.retrained, args.export)
    except (ValueError, OSError, EOFError, KeyError) as exc:
        parser.error(str(exc))
    action = "exported" if args.export else "verified"
    print(f"Holdout tables {action} in {time.perf_counter() - start:.3f} seconds.")
