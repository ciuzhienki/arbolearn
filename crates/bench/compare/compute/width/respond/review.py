"""Use all seven development scenarios and both stress cases in the fixed screen."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import frames
from compile import HERE, hashes, sha
from frames import FILES, LAWS, META, METHODS, SIZES, emit, formatted, require

RADIUS = math.sqrt(8 * math.log(2 * 2752 / 0.05) / 1024)
EXPENSE = "roots active history visits calls steps pairs partial history_ns search_ns model_ns observe_ns simulation_ns"
PHYSICAL = "roots active history visits calls steps pairs partial audit_pairs audit_steps history_ns search_ns model_ns prep_ns cue_ns alarm_ns direct_ns half_ns simulation_ns audit_ns"


def table(header, entries):
    def fmt(x):
        return format(x, ".12g") if isinstance(x, float) else str(x)

    return "".join(
        "\t".join(map(fmt, row)) + "\n" for row in [header.split(), *entries]
    )


def gain(r, j):
    return r.batches[j].switch * r.net / 1024


def harm(r, j):
    x = gain(r, j)
    if not r.batches[j].switch:
        return (0, 0, 0)
    return (
        int(x <= -0.25),
        int(x + RADIUS <= -0.25),
        int(x - RADIUS <= -0.25 < x + RADIUS),
    )


def index_values(rows, statistic, mixed):
    width = 7 if mixed else 1
    require(len(rows) % width == 0, "index blocks")
    values = []
    for start in range(0, len(rows), width):
        block = rows[start : start + width]
        require(all(r.index == len(values) for r in block), "paired index")
        if mixed:
            require([r.rule for r in block] == list(range(7)), "scenario coverage")
            values.append(
                (6 * statistic(block[0]) + sum(map(statistic, block[1:]))) / 12
            )
        else:
            values.append(statistic(block[0]))
    return values


def select(rows):
    totals = [
        sum((6 if r.rule == 0 else 1) * r.net * r.batches[j].switch for r in rows)
        for j in (1, 2, 3)
    ]
    best = 1 + totals.index(max(totals))
    scores = [
        (METHODS[j], total / (12 * 1024 * SIZES["tune"]), int(j == best))
        for j, total in enumerate(totals, 1)
    ]
    return best, table("method gain selected", scores)


def lock(path, selection, create):
    receipt = {
        k: sha((path / k).read_bytes())
        for k in ("fit.txt", "tune.gz", "registration.json")
    }
    receipt["selection.tsv"] = sha(selection.encode())
    emit(path / "lock.json", formatted(receipt), create)


def counts(rows, method):
    result = Counter()
    for r in rows:
        result.update(r.cost(method))
    return tuple(result[k] for k in EXPENSE.split())


def physical(rows):
    result = Counter()
    for r in rows:
        result.update(r.common)
        result.update(
            dict(
                zip(
                    ("prep_ns", "cue_ns", "alarm_ns", "direct_ns", "half_ns"),
                    r.timing,
                    strict=True,
                )
            )
        )
        result.update(
            audit_pairs=1024 * int(r.status == 4),
            audit_steps=r.audit_steps,
            audit_ns=r.audit_ns,
        )
        for b in r.batches:
            result.update(
                steps=b.steps, pairs=b.pairs, partial=b.partial, simulation_ns=b.ns
            )
    return tuple(result[k] for k in PHYSICAL.split())


def observation(rows):
    status = Counter(r.status for r in rows)
    return (
        len(rows),
        *(status[i] for i in range(5)),
        sum(r.opportunities < r.onset for r in rows),
        sum(r.opportunities == r.onset for r in rows),
        sum(r.cue for r in rows),
        sum(bool(r.alarm) for r in rows),
        sum(0 < r.alarm <= r.onset for r in rows),
    )


def conditional(delta, frequency):
    mass = statistics.fmean(frequency)
    if mass == 0:
        return ("-",) * 3
    effect = statistics.fmean(delta) / mass
    influence = [(x - effect * y) / mass for x, y in zip(delta, frequency, strict=True)]
    half = 1.96 * statistics.stdev(influence) / math.sqrt(len(influence))
    return (effect, effect - half, effect + half) if half > 0 else (effect, "-", "-")


def diagnostics(label, name, delta, severity):
    def limits(kind, sample, relation, margin):
        avg = statistics.fmean(sample)
        se = statistics.stdev(sample) / math.sqrt(len(sample))
        lower, upper = avg - 1.96 * se, avg + 1.96 * se
        passes = {">": lower > margin, ">=": lower >= margin, "<=": upper <= margin}
        return (
            label,
            kind,
            name,
            avg,
            se,
            lower,
            upper,
            relation,
            margin,
            int(se > 0 and passes[relation]),
        )

    if label == "main" and name in ("raw", "direct", "cue", "tuned", "uniform", "half"):
        yield limits("gain", delta, ">", 0.005 if name == "raw" else 0.001)
    if label == "uniform" and name == "uniform":
        yield limits("gain", delta, ">=", -0.005)
    if label in ("main", "diagonal", "reset") and name == "direct":
        yield limits("excess", severity, "<=", 0.02)
    if label in ("diagonal", "reset") and name in ("raw", "uniform"):
        yield limits("gain", delta, ">=", -0.005)
        yield limits("excess", severity, "<=", 0.02)


def evaluate(rows, methods):
    quality = []
    contrasts = []
    cases = []
    means = {}
    limits = []
    for label, subset in [
        ("main", [r for r in rows if r.rule < 7]),
        *((name, [r for r in rows if r.rule == i]) for i, name in enumerate(LAWS)),
    ]:

        def values(statistic, group=subset, mixed=label == "main"):
            return index_values(group, statistic, mixed)

        def mean(statistic):
            return statistics.fmean(values(statistic))

        for name, method in methods.items():
            scores = values(lambda r, j=method: gain(r, j))
            switches = sum(r.batches[method].switch for r in subset)
            changed = mean(lambda r, j=method: r.batches[j].switch)
            rate = mean(lambda r, j=method: harm(r, j)[0])
            switch_risk = rate / changed if changed else "-"
            n = len(scores)
            lowest = min(subset, key=lambda r, j=method: gain(r, j))
            worst = gain(lowest, method)
            if worst < 0 and label != "main":
                cases.append(
                    (
                        label,
                        name,
                        lowest.index,
                        lowest.onset,
                        lowest.alarm,
                        *lowest.pair,
                        worst,
                    )
                )
            amounts = [sum(harm(r, method)[k] for r in subset) for k in range(3)]
            quality.append(
                (
                    label,
                    name,
                    len(subset),
                    switches,
                    *amounts,
                    changed,
                    rate,
                    switch_risk,
                    statistics.fmean(scores),
                    statistics.stdev(scores) / math.sqrt(n),
                    worst,
                )
            )
            delta = values(lambda r, j=method: gain(r, 6) - gain(r, j))
            different = sum(
                r.batches[6].switch != r.batches[method].switch for r in subset
            )
            frequency = values(
                lambda r, j=method: int(r.batches[6].switch != r.batches[j].switch)
            )
            severity = values(lambda r, j=method: harm(r, 6)[0] - harm(r, j)[0])
            limits.extend(diagnostics(label, name, delta, severity))
            contrasts.append(
                (
                    label,
                    name,
                    different,
                    statistics.fmean(delta),
                    statistics.stdev(delta) / math.sqrt(n),
                    sum(x > 0 for x in delta),
                    sum(x == 0 for x in delta),
                    sum(x < 0 for x in delta),
                    *conditional(delta, frequency),
                )
            )
            means[label, name] = (statistics.fmean(delta), different, rate)
    return quality, contrasts, cases, means, limits


def screen(means):
    checks = []
    for name in ("raw", "direct", "cue", "tuned", "uniform"):
        margin = 0.005 if name == "raw" else 0.001
        score = means["main", name][0]
        checks.append(("main", "gain", name, score, ">", margin, int(score > margin)))
    count = means["main", "direct"][1]
    checks.append(("main", "different", "direct", count, ">=", 24, int(count >= 24)))
    plain = means["uniform", "uniform"][0]
    checks.append(
        ("uniform", "gain", "uniform", plain, ">=", -0.005, int(plain >= -0.005))
    )
    for name in ("main", "diagonal", "reset"):
        difference = means[name, "alarm"][2] - means[name, "direct"][2]
        checks.append(
            (name, "excess", "direct", difference, "<=", 0.02, int(difference <= 0.02))
        )
    return checks


def tables(stages, best):
    methods = {name: j for j, name in enumerate(METHODS)}
    methods["tuned"] = best
    quality, contrasts, cases, means, limits = evaluate(stages["probe"], methods)
    return {
        "limits.tsv": table(
            "population metric control mean se lower upper requirement margin passed",
            limits,
        ),
        "screen.tsv": table(
            "population metric control observed requirement margin passed",
            screen(means),
        ),
        "quality.tsv": table(
            "population method games switches severe certain unresolved switch_rate severe_rate conditional gain se worst",
            quality,
        ),
        "paired.tsv": table(
            "population control different mean se positive ties negative conditional lower upper",
            contrasts,
        ),
        "cases.tsv": table("scenario method index onset alarm base rival gain", cases),
        "observation.tsv": table(
            "stage scenario games ended forced solved no_rival active shortfall equal cue alarm early",
            [
                (phase, label, *observation([r for r in rows if r.rule == k]))
                for phase, rows in stages.items()
                for k, label in enumerate(LAWS[: 7 if phase == "tune" else 9])
            ],
        ),
        "work.tsv": table(
            "stage method " + EXPENSE,
            [
                (phase, name, *counts(rows, k))
                for phase, rows in stages.items()
                for name, k in methods.items()
            ],
        ),
        "collection.tsv": table(
            "stage " + PHYSICAL,
            [(phase, *physical(rows)) for phase, rows in stages.items()],
        ),
    }


def run(path, work, out, workers):
    create = bool(work)
    require(create == bool(out) and workers in (1, 2), "options")
    if not create:
        emit(HERE / "records.sha256", hashes(path, FILES), False)
    header = frames.register(path, work)
    if create:
        clocks = {"tune": frames.collect("tune", path, work, header, workers)}
    tune = frames.read(path, "tune")
    best, selection = select(tune)
    lock(path, selection, create)
    if create:
        clocks["probe"] = frames.collect("probe", path, work, header, workers)
        emit(path / "clocks.json", formatted(clocks), True)
    clocks = json.loads((path / "clocks.json").read_bytes())
    require(set(clocks) == set(SIZES) and min(clocks.values()) > 0, "collection clocks")
    probe = frames.read(path, "probe")
    result = tables({"tune": tune, "probe": probe}, best)
    result["selection.tsv"] = selection
    result["records.sha256"] = hashes(path, FILES)
    result.update({f: (path / f).read_text() for f in META})
    if create:
        out.mkdir(parents=True, exist_ok=False)
    for file, text in result.items():
        emit((out if create else HERE) / file, text, create)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--collect", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run(args.records, args.collect, args.out, args.workers)
