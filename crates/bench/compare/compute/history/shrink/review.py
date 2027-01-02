# usage: review.py --records DIR [--retrained] [--export DIR]
"""Score frozen mixtures, compare paired returns, and check the evidence before training."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import statistics as st
from array import array
from collections import defaultdict
from pathlib import Path

import data
import stats
from data import (
    BLIND,
    BUDGETS,
    FILES,
    HERE,
    PANELS,
    TASKS,
    digest,
    manifest,
    oracle,
    read_panel,
    require,
    text,
)

CELLS = tuple(itertools.product(TASKS, BUDGETS))
DIAGNOSTICS = (("shrink", "naive"), ("shrink", "constant"), ("shrink", "swapped"))
WINDOWS = ("uniform", "fixed", "blend", "shrink", "naive", "constant", "swapped")


def development(folder, root):
    histories = defaultdict(list)
    for batch in read_panel(folder, "development", root):
        for fit in batch:
            histories[fit.job.task, fit.budget, fit.rule].append(fit)
    chosen = {}
    grid = [("task", "updates", "rule", "fraction", "mean")]
    cache = {}
    for key, rule in data.fixed().items():
        task, budget = key
        sources = TASKS[:2] if task == "service" else (task,)
        fits = [fit for src in sources for fit in histories[src, budget, rule]]
        require(
            len(fits) == len(sources) * PANELS["development"],
            "development transfer rule",
        )
        constant = st.fmean(fit.weight for fit in fits)
        candidates = sorted({*(x / 20 for x in range(21)), constant})
        means = {}
        for w in candidates:
            total = []
            for fit in fits:
                slot = id(fit), w
                if slot not in cache:
                    rows = oracle.table(fit.job.task, "seeds")
                    cache[slot] = oracle.score(fit.predictions(w), rows).value
                total.append(cache[slot])
            means[w] = st.fmean(total)
            grid.append((*key, rule, w, means[w]))
        chosen[key] = max(candidates, key=means.__getitem__), constant
    return chosen, text(grid)


def controls(chosen):
    rules = data.fixed()
    return text(
        [
            ("task", "updates", "rule", "blend", "constant"),
            *(
                (*k, rules[k], format(a, ".17g"), format(b, ".17g"))
                for k, (a, b) in chosen.items()
            ),
        ]
    )


def disagreement(a, b):
    return sum(i != j for i, j in zip(a, b, strict=True))


def observe(fit, peer, choice, blind):
    require(
        fit.job.task == peer.job.task and fit.job.pair ^ 1 == peer.job.pair,
        "exchange pair",
    )
    blend, constant = choice
    weights = (0.0, 1.0, blend, fit.weight, fit.naive, constant, peer.weight)
    cache = {}
    results = {}
    for name, w in zip(WINDOWS, weights, strict=True):
        if w not in cache:
            predictions = fit.predictions(w)
            cache[w] = {
                split: oracle.score(predictions, oracle.table(fit.job.task, split))
                for split in (oracle.RANGES if blind else ("seeds",))
                if split != "transfer" or fit.job.task != "service"
            }
        results[name] = cache[w]
    return results


def calibration(fit, results):
    m, v0, v1, vs = fit.estimates
    truth = results["fixed"]["inside"].value - results["uniform"]["inside"].value
    proxy_u = disagreement(results["uniform"]["seeds"].actions, fit.actions[:30])
    proxy_f = disagreement(results["fixed"]["seeds"].actions, fit.actions[30:])
    return (m, truth, v0, v1, vs, fit.weight, fit.naive, proxy_u, proxy_f)


def calibration_table(observations):
    yield (
        "task",
        "updates",
        "n",
        "signal",
        "realized",
        "rmse",
        "correlation",
        "positive",
        "positive_correct",
        "sign_match",
        "coverage",
        "weight",
        "naive",
        "weight_zero",
        "weight_one",
        "weight_sd",
        "proxy_uniform",
        "proxy_fixed",
        "within_dominates",
        "lag_dominates",
    )
    for key in CELLS:
        rows = observations[key]
        n = len(rows)
        m, truth, v0, v1, vs, w, naive, u, f = zip(*rows, strict=True)
        positive = sum(x > 0 for x in m)
        signs = sum(x * y > 0 or x == y == 0 for x, y in zip(m, truth, strict=True))
        coverage = sum(
            abs(x - y) <= 1.96 * math.sqrt(max(a, b, c)) for x, y, a, b, c, *_ in rows
        )
        yield (
            *key,
            n,
            st.fmean(m),
            st.fmean(truth),
            math.sqrt(st.fmean((x - y) ** 2 for x, y in zip(m, truth, strict=True))),
            st.correlation(m, truth),
            positive,
            sum(x > 0 and y > 0 for x, y in zip(m, truth, strict=True)),
            signs / n,
            coverage / n,
            st.fmean(w),
            st.fmean(naive),
            w.count(0.0),
            w.count(1.0),
            st.stdev(w),
            sum(u) / (30 * n),
            sum(f) / (30 * n),
            sum(c > max(a, b) for a, b, c in zip(v0, v1, vs, strict=True)),
            sum(b > max(a, c) for a, b, c in zip(v0, v1, vs, strict=True)),
        )


def evaluate(folder, seeds, panels, chosen):
    blind = panels == BLIND
    totals = defaultdict(lambda: [0.0] * 7)
    deltas = defaultdict(lambda: array("d"))
    worst = {}
    observations = defaultdict(list)
    for panel in panels:
        iterator = read_panel(folder, panel, seeds[panel])
        for left, right in zip(iterator, iterator, strict=True):
            for batch, partner in ((left, right), (right, left)):
                for fit, peer in zip(batch[:2], partner[:2], strict=True):
                    key = fit.job.task, fit.budget
                    results = observe(fit, peer, chosen[key], blind)
                    if blind:
                        observations[key].append(calibration(fit, results))
                    for split in results["uniform"]:
                        for name, result in results.items():
                            sums = totals[*key, split, name]
                            sums[0] += 1
                            for i, x in enumerate(result[split][:-1], 1):
                                sums[i] += x
                        for a, b in stats.PAIRS + DIAGNOSTICS:
                            candidate = results[a][split]
                            base = results[b][split]
                            delta = candidate.value - base.value
                            group = (*key, split, a, b)
                            deltas[group].append(delta)
                            if group not in worst or delta < worst[group][0]:
                                worst[group] = (
                                    delta,
                                    panel,
                                    fit.job.pair,
                                    candidate.actions,
                                    base.actions,
                                )
    matrix = [
        (
            "task",
            "updates",
            "split",
            "readout",
            "n",
            "return",
            "regret",
            "agreement",
            "optimal",
            "near",
            "gap_mae",
        )
    ]
    for key, (n, *sums) in totals.items():
        require(n == sum(PANELS[p] for p in panels), "incomplete paired group")
        matrix.append((*key, int(n), *(x / n for x in sums)))
    return text(matrix), deltas, worst, observations


def contrasts(deltas):
    yield (
        "task",
        "updates",
        "candidate",
        "reference",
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
        "forward_upper",
        "reverse_upper",
        "verdict",
    )
    cells = [
        [
            deltas[*key, "inside", name, "fixed"]
            for name in ("uniform", "blend", "shrink")
        ]
        for key in CELLS
    ]
    for (key, (a, b)), limits in zip(
        itertools.product(CELLS, stats.PAIRS), stats.bootstrap(cells), strict=True
    ):
        values = deltas[*key, "inside", a, b]
        yield (*key, a, b, *stats.verdict(values, limits))


def descriptive(deltas):
    yield (
        "task",
        "updates",
        "split",
        "candidate",
        "reference",
        "n",
        "mean",
        "units",
        "se",
        "wins",
        "ties",
        "losses",
        "minimum",
        "maximum",
        "severe",
        "reverse",
    )
    for key, values in deltas.items():
        units = (
            values
            if key[-1] != "swapped"
            else [(a + b) / 2 for a, b in zip(values[::2], values[1::2], strict=True)]
        )
        yield (
            *key,
            len(values),
            st.fmean(values),
            len(units),
            st.stdev(units) / math.sqrt(len(units)),
            *stats.sides(values),
        )


def cases(worst):
    yield (
        "task",
        "updates",
        "split",
        "candidate",
        "reference",
        "minimum",
        "panel",
        "pair",
        "start",
        "start_delta",
        "from",
        "to",
    )
    for key, (delta, panel, pair, after, before) in worst.items():
        rows = oracle.table(key[0], key[2])
        costs = [
            a - b
            for a, b in zip(
                oracle.start_values(after, rows),
                oracle.start_values(before, rows),
                strict=True,
            )
        ]
        i = costs.index(min(costs))
        yield (
            *key,
            delta,
            panel,
            pair,
            i + oracle.RANGES[key[2]][0],
            costs[i],
            before[i],
            after[i],
        )


def check(folder, seeds):
    env = json.loads((folder / "environment.json").read_text())
    require(
        env["source_sha256"] == data.source() and env["seed_sha256"] == digest(seeds),
        "wrong source or seeds",
    )
    require(
        env["selection_sha256"] == digest(folder / "selected.tsv"), "control digest"
    )
    require(set(env["panels"]) == set(PANELS) and env["jobs"] > 0, "panel metadata")
    require(
        all(
            env[k]
            for k in (
                "arch",
                "processor",
                "compiler",
                "system",
                "flags",
                "contention",
                "python",
                "synchronization",
            )
        ),
        "missing environment",
    )
    yield ("panel", "bytes", "sha256")
    for p in PANELS:
        meta = env["panels"][p]
        path = folder / f"{p}.bin.gz"
        require(
            meta["sha256"] == digest(path) and meta["seconds"] > 0,
            "compressed input digest",
        )
        if p != "development":
            require(
                meta["selection_sha256"] == env["selection_sha256"],
                "unlocked selection",
            )
        with gzip.open(path, "rb") as file:
            h = hashlib.sha256()
            count = 0
            while chunk := file.read(1024**2):
                h.update(chunk)
                count += len(chunk)
        require(
            meta["payload_sha256"] == h.hexdigest() and meta["bytes"] == count,
            "payload digest",
        )
        yield p, count, h.hexdigest()


def report(folder, retrained=False, export=None):
    outputs = {}
    missing = [f for f in FILES if not (folder / f).is_file()]
    require(not missing, f"missing shrink records {missing}")
    if not retrained:
        outputs["records.sha256"] = manifest(folder, FILES)
        if export is None:
            require(
                outputs["records.sha256"] == (HERE / "records.sha256").read_text(),
                "archive digest changed",
            )
    seeds = data.roots(HERE / "seeds.tsv")
    outputs["payload.tsv"] = text(check(folder, HERE / "seeds.tsv"))
    chosen, outputs["development.tsv"] = development(folder, seeds["development"])
    outputs["selected.tsv"] = controls(chosen)
    require(
        outputs["selected.tsv"] == (folder / "selected.tsv").read_text(),
        "selection mismatch",
    )
    outputs["validation.tsv"], *_ = evaluate(folder, seeds, ("validation",), chosen)
    outputs["matrix.tsv"], deltas, worst, obs = evaluate(folder, seeds, BLIND, chosen)
    outputs["calibration.tsv"] = text(calibration_table(obs))
    outputs["descriptive.tsv"] = text(descriptive(deltas))
    outputs["cases.tsv"] = text(cases(worst))
    outputs["contrasts.tsv"] = text(contrasts(deltas))
    for name, summary in outputs.items():
        if export is not None:
            export.mkdir(exist_ok=True)
            with (export / name).open("x") as file:
                file.write(summary)
        else:
            require((HERE / name).read_text() == summary, f"changed summary {name}")


def main():
    parser = argparse.ArgumentParser(
        usage="review.py --records DIR [--retrained] [--export DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    try:
        report(args.records, args.retrained, args.export)
    except (KeyError, ValueError, EOFError, OSError) as exc:
        parser.error(str(exc))
    print(
        "Shrink tables exported."
        if args.export
        else "Shrink observations and tables verified."
    )


if __name__ == "__main__":
    main()
