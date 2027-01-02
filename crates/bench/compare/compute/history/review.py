# usage: review.py --records DIR [--retrained] [--export DIR]
"""Verify every input, rebuild the development controls, and score the paired observations."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import audit
from oracle import EPS, RANGES, score, start_values, table
from records import (
    AVERAGES,
    BUDGETS,
    FILES,
    FIXED,
    HERE,
    PANELS,
    RANKS,
    SINGLES,
    TASKS,
    digest,
    manifest,
    read_panel,
    require,
    roots,
    source,
)

BLIND = ("a", "b")
READOUTS = SINGLES + AVERAGES + ("nine",)
ORDER = tuple(reversed(SINGLES)) + FIXED
FAMILY = 24
TAIL = 0.05 / (2 * FAMILY)
Z = statistics.NormalDist().inv_cdf(1.0 - TAIL)


def text(rows):
    return "".join(
        "\t".join(f"{v:.8f}" if isinstance(v, float) else str(v) for v in row) + "\n"
        for row in rows
    )


def groups(folder, seeds, panels):
    results = defaultdict(list)
    training = defaultdict(list)
    schedules = defaultdict(list)
    for panel in panels:
        for fit in read_panel(folder, panel, seeds[panel]):
            info = audit.verify(fit)
            task = fit.job.task
            training[task, fit.budget, fit.loss].append((*fit.metrics, *info))
            if fit.loss == "huber":
                schedules[task, fit.budget].append((fit.models, fit.probes))
            fit.scores["nine"] = tuple(
                math.fsum(q) / 9
                for q in zip(*(fit.scores[k] for k in SINGLES), strict=True)
            )
            for split in RANGES if panel in BLIND else ("seeds",):
                if split == "transfer" and task == "service":
                    continue
                rows = table(task, split)
                for name, predictions in fit.scores.items():
                    key = (task, fit.budget, split, fit.loss, name)
                    results[key].append(score(predictions, rows))
    return results, training, schedules


def mean(rows):
    return statistics.fmean(r.value for r in rows)


def select(dev):
    choices = {}
    for task, budget in itertools.product(TASKS, BUDGETS):
        sources = TASKS[:2] if task == "service" else (task,)

        def value(loss, name, sources=sources, budget=budget):
            return statistics.fmean(
                mean(dev[source, budget, "seeds", loss, name]) for source in sources
            )

        step = max(reversed(SINGLES), key=lambda k, value=value: value("huber", k))
        fixed = max(ORDER, key=lambda k, value=value: value("huber", k))
        rank, readout = max(
            itertools.product(RANKS, ORDER), key=lambda pair, value=value: value(*pair)
        )
        choices[task, budget] = (step, fixed, rank, readout)
    return choices


def controls(choices):
    return text(
        [
            ("task", "updates", "checkpoint", "fixed", "ranking", "rank_readout"),
            *((task, budget, *choice) for (task, budget), choice in choices.items()),
        ]
    )


def differences(candidate, baseline):
    return [a.value - b.value for a, b in zip(candidate, baseline, strict=True)]


def signs(values):
    wins = sum(v > EPS for v in values)
    losses = sum(v < -EPS for v in values)
    return wins, len(values) - wins - losses, losses, min(values)


def matrix(results, choices):
    yield (
        "task",
        "updates",
        "split",
        "loss",
        "readout",
        "return",
        "regret",
        "agreement",
        "optimal",
        "near",
        "gap_mae",
        "wins",
        "ties",
        "losses",
        "minimum",
    )
    for key, rows in results.items():
        task, budget, split, *_ = key
        baseline = results[task, budget, split, "huber", choices[task, budget][1]]
        means = [
            statistics.fmean(column) for column in list(zip(*rows, strict=True))[:-1]
        ]
        yield (*key, *means, *signs(differences(rows, baseline)))


def costs(training):
    yield (
        "task",
        "updates",
        "loss",
        "n",
        "huber",
        "objective",
        "rank_scale",
        "late_huber",
        "window",
        "resets",
        "zero_var_jumps",
        "confidence",
        "surprise",
        "samples",
        "online_rows",
        "target_rows",
        "probe_rows",
        "evidence_bytes",
    )
    for (task, budget, loss), metrics in training.items():
        averages = (statistics.fmean(col) for col in zip(*metrics, strict=True))
        yield (
            task,
            budget,
            loss,
            len(metrics),
            *averages,
            90 * budget,
            30 * budget,
            20 * (1 + budget // 28),
            270,
            1440 if loss in ("reliable", "warm") else 0,
        )


def comparisons(choice):
    step, fixed, ranking, rank_readout = choice
    return (
        ("huber", "uniform", "huber", step),
        ("huber", "stable", "huber", fixed),
        ("huber", "confidence", "huber", fixed),
        ("reliable", rank_readout, ranking, rank_readout),
    )


def upper_bound(count, n):
    """Exact one-sided binomial inversion with the same family size."""
    if count == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = math.fsum(
            math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(count + 1)
        )
        if cdf > 0.05 / FAMILY:
            lo = p
        else:
            hi = p
    return hi


def intervals(values, index, draws=32768):
    n = len(values)
    center = statistics.fmean(values)
    radius = Z * statistics.stdev(values) / math.sqrt(n)
    rng = random.Random(3860 + index)
    estimates = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(draws))
    tail = int(TAIL * draws)
    return center - radius, center + radius, estimates[tail], estimates[-tail - 1]


def contrasts(results, choices):
    comparisons_table = [
        (
            "task",
            "updates",
            "split",
            "loss",
            "readout",
            "base_loss",
            "base_readout",
            "n",
            "mean",
            "a",
            "b",
            "wins",
            "ties",
            "losses",
            "minimum",
            "severe",
            "normal_lo",
            "normal_hi",
            "resample_lo",
            "resample_hi",
            "severe_upper",
            "pass",
        )
    ]
    cases = [
        (
            "task",
            "updates",
            "loss",
            "readout",
            "panel",
            "pair",
            "delta",
            "start",
            "start_delta",
            "base_action",
            "action",
        )
    ]
    index = 0
    for task, budget, split in itertools.product(TASKS, BUDGETS, RANGES):
        if split == "transfer" and task == "service":
            continue
        for loss, name, base_loss, base_name in comparisons(choices[task, budget]):
            rows = results[task, budget, split, loss, name]
            base = results[task, budget, split, base_loss, base_name]
            changes = differences(rows, base)
            require(len(changes) == 128, "paired count")
            a, b = statistics.fmean(changes[:64]), statistics.fmean(changes[64:])
            severe = sum(delta <= -0.025 for delta in changes)
            tests = ("-",) * 6
            if split == "inside":
                lo, hi, blo, bhi = intervals(changes, index)
                upper = upper_bound(severe, len(changes))
                passed = min(lo, blo, a, b) > 0 and upper < 0.05
                tests = lo, hi, blo, bhi, upper, int(passed)
                index += 1
                i = changes.index(min(changes))
                law = table(task, split)
                before = start_values(base[i].actions, law)
                after = start_values(rows[i].actions, law)
                worst = min(
                    range(len(before)),
                    key=lambda j, old=before, new=after: new[j] - old[j],
                )
                cases.append(
                    (
                        task,
                        budget,
                        loss,
                        name,
                        BLIND[i // 64],
                        i % 64,
                        changes[i],
                        RANGES[split][0] + worst,
                        after[worst] - before[worst],
                        base[i].actions[worst],
                        rows[i].actions[worst],
                    )
                )
            comparisons_table.append(
                (
                    task,
                    budget,
                    split,
                    loss,
                    name,
                    base_loss,
                    base_name,
                    len(changes),
                    statistics.fmean(changes),
                    a,
                    b,
                    *signs(changes),
                    severe,
                    *tests,
                )
            )
    require(index == FAMILY, "primary family size")
    return text(comparisons_table), text(cases)


def schedule(probes, name):
    if name == "stable":
        k = int(probes[-3])
        weights = [0.0] * (9 - k) + [1.0] * k
    else:
        weights = probes[1::3] if name == "confidence" else probes[2::3]
    total = math.fsum(weights)
    return [w / total for w in weights]


def exchange(histories, probes, blind):
    """Pair adjacent trajectories only for this descriptive control."""
    yield (
        "task",
        "updates",
        "readout",
        "own",
        "swapped",
        "development",
        "pairs",
        "own_minus_swapped",
        "cluster_se",
        "own_minus_development",
        "sd_final_mass",
    )
    for (task, budget), runs in probes.items():
        sources = TASKS[:2] if task == "service" else (task,)
        law = table(task, "inside")
        for name in ("stable", "confidence", "surprise"):
            training = [
                schedule(p, name) for src in sources for _, p in histories[src, budget]
            ]
            fixed = [statistics.fmean(col) for col in zip(*training, strict=True)]
            own = [r.value for r in blind[task, budget, "inside", "huber", name]]
            swapped, frozen = [], []
            for i, (models, _) in enumerate(runs):
                partner = schedule(runs[i ^ 1][1], name)
                for masses, target in ((partner, swapped), (fixed, frozen)):
                    q = audit.project(audit.mix(models, masses), 54)
                    target.append(score(q, law).value)
            differences = [a - b for a, b in zip(own, swapped, strict=True)]
            pairs = [
                statistics.fmean(differences[i : i + 2])
                for i in range(0, len(differences), 2)
            ]
            yield (
                task,
                budget,
                name,
                statistics.fmean(own),
                statistics.fmean(swapped),
                statistics.fmean(frozen),
                len(pairs),
                statistics.fmean(pairs),
                statistics.stdev(pairs) / math.sqrt(len(pairs)),
                statistics.fmean(own) - statistics.fmean(frozen),
                statistics.stdev(schedule(p, name)[-1] for _, p in runs),
            )


def check_environment(folder, seeds_file):
    env = json.loads((folder / "environment.json").read_text())
    require(env["source_sha256"] == source(), "source digest")
    require(env["seeds_sha256"] == digest(seeds_file), "seed digest")
    require(
        env["selection_sha256"] == digest(folder / "selected.tsv"), "selection digest"
    )
    for label in (
        "arch",
        "processor",
        "compiler",
        "flags",
        "python",
        "system",
        "synchronization",
        "contention",
    ):
        require(env[label], f"missing {label}")
    require(env["jobs"] > 0 and set(env["panels"]) == set(PANELS), "panel environment")
    for panel, info in env["panels"].items():
        checksum = hashlib.sha256()
        size = 0
        with gzip.open(folder / f"{panel}.bin.gz", "rb") as raw:
            while chunk := raw.read(1024**2):
                checksum.update(chunk)
                size += len(chunk)
        require(
            checksum.hexdigest() == info["payload_sha256"] and size == info["bytes"],
            f"payload mismatch in {panel}",
        )
        require(
            info["seconds"] > 0 and info["bytes"] > 0, f"invalid timing for {panel}"
        )
        require(
            info["sha256"] == digest(folder / f"{panel}.bin.gz"),
            f"damaged {panel} observations",
        )
        if panel != "development":
            require(
                info["selection_sha256"] == env["selection_sha256"], "controls changed"
            )
    return text(
        [
            ("panel", "bytes", "sha256"),
            *(
                (p, env["panels"][p]["bytes"], env["panels"][p]["payload_sha256"])
                for p in PANELS
            ),
        ]
    )


def report(folder, retrained=False, export=None):
    if not folder.is_dir():
        raise FileNotFoundError(f"missing history records directory {folder}")
    missing = [f for f in FILES if not (folder / f).is_file()]
    require(not missing, f"missing history records {missing}")
    outputs = {}
    if not retrained:
        original = manifest(folder, FILES)
        if export is None:
            require(
                original == (HERE / "records.sha256").read_text(),
                "archive digest changed",
            )
        outputs["records.sha256"] = original
    seed_file = HERE / "seeds.tsv"
    seeds = roots(seed_file)
    outputs["payload.tsv"] = check_environment(folder, seed_file)
    dev, _, histories = groups(folder, seeds, ("development",))
    choices = select(dev)
    outputs["selected.tsv"] = controls(choices)
    require(
        outputs["selected.tsv"] == (folder / "selected.tsv").read_text(),
        "controls differ from development",
    )
    outputs["development.tsv"] = text(matrix(dev, choices))
    validation, _, _ = groups(folder, seeds, ("validation",))
    outputs["validation.tsv"] = text(matrix(validation, choices))
    blind, training, probes = groups(folder, seeds, BLIND)
    outputs["exchange.tsv"] = text(exchange(histories, probes, blind))
    outputs["matrix.tsv"] = text(matrix(blind, choices))
    outputs["costs.tsv"] = text(costs(training))
    outputs["contrasts.tsv"], outputs["cases.tsv"] = contrasts(blind, choices)
    for name, output in outputs.items():
        if export is not None:
            export.mkdir(exist_ok=True)
            with (export / name).open("x") as file:
                file.write(output)
        else:
            require((HERE / name).read_text() == output, f"changed summary {name}")


def main():
    parser = argparse.ArgumentParser(
        usage="review.py --records DIR [--retrained] [--export DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    try:
        report(args.records, args.retrained, args.export)
    except (KeyError, ValueError, OSError, EOFError) as exc:
        parser.error(str(exc))
    print(
        "History tables exported."
        if args.export
        else "History records and all tables verified."
    )


if __name__ == "__main__":
    main()
