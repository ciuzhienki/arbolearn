# usage: review.py --records DIR [--retrained] [--export DIR]
"""Rebuild control selection, source evidence, direct returns, and paired inferences offline."""

import argparse
import gzip
import hashlib
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import panel
import stats
import values
from data import text
from panel import BLIND, CANDIDATES, FILES, GRID, HERE, PANELS, choose, digest, require

METHODS = (*CANDIDATES, "select", "exact_source", "target_best", "swapped", "extended")
COMPARISONS = ((0, 2), (3, 2), (3, 1), (3, 0))
INDEX = ("source", "updates", "task", "start")
GROUP = (*INDEX, "candidate", "reference")
SIDES = ("wins", "ties", "losses", "minimum", "maximum", "severe", "reverse")


def best(scores):
    singles = scores[7:][::-1]
    return 8 - choose(singles), choose(scores[1:7])


def controls(selected):
    return text(
        [
            ("source", "updates", "single", "fixed"),
            *((s, b, GRID[7 + c], GRID[1 + f]) for (s, b), (c, f) in selected.items()),
        ]
    )


def development(folder, root):
    groups = defaultdict(list)
    for fit in panel.read(folder, "development", root, {}):
        groups[fit.job.source, fit.budget].append(tuple(map(st.fmean, fit.samples)))
    chosen = {}
    rows = [("source", "updates", "readout", "n", "source_return", "se")]
    for key, fits in groups.items():
        means = []
        for name, obs in zip(GRID, zip(*fits, strict=True), strict=True):
            means.append(st.fmean(obs))
            rows.append(
                (*key, name, len(obs), means[-1], st.stdev(obs) / math.sqrt(len(obs)))
            )
        chosen[key] = best(means)
    return chosen, text(rows)


def checked_payoff(task, start, actions):
    value = values.payoff(task, start, actions)
    require(
        abs(value - values.forward(task, start, actions)) < 1e-12,
        "policy return mismatch",
    )
    return value


def validation(folder, root, selected):
    groups = defaultdict(list)
    for fit in panel.read(folder, "validation", root, selected):
        for i, method in enumerate(METHODS[:4]):
            j = fit.selected if i == 3 else i
            groups[fit.job.source, fit.budget, method].append(
                (
                    st.fmean(fit.samples[j]),
                    checked_payoff(fit.job.source, 0, fit.actions[j]),
                )
            )
    rows = [
        (
            "source",
            "updates",
            "method",
            "n",
            "estimated",
            "actual",
            "optimism",
            "actual_se",
        )
    ]
    for key, runs in groups.items():
        sampled, actual = zip(*runs, strict=True)
        a, b = st.fmean(sampled), st.fmean(actual)
        rows.append(
            (*key, len(runs), a, b, a - b, st.stdev(actual) / math.sqrt(len(runs)))
        )
    return text(rows)


def blind(folder, roots, selected):
    groups = defaultdict(list)
    for name in BLIND:
        for fit in panel.read(folder, name, roots[name], selected):
            groups[fit.job.source, fit.budget].append(fit)
    for (source, budget), fits in groups.items():
        require(len(fits) == 2048, "wrong blind panel size")
        predictions = [tuple(map(st.fmean, f.samples)) for f in fits]
        truth = [
            tuple(checked_payoff(source, 0, a[:30]) for a in f.actions) for f in fits
        ]
        for task in (source, *values.TARGETS):
            for start, end in ((0, 30), (30, 54)):
                rows = []
                agreements = [0] * 6
                for i, fit in enumerate(fits):
                    endpoints = tuple(
                        checked_payoff(task, start, a[start:end]) for a in fit.actions
                    )
                    rankings = (
                        *values.order(predictions[i], truth[i]),
                        *values.order(predictions[i], endpoints),
                        *values.order(truth[i], endpoints),
                    )
                    for j, count in enumerate(rankings):
                        agreements[j] += count
                    # Both panels have an even number of pairs. Exchange only the selected index.
                    ids = (
                        0,
                        1,
                        2,
                        fit.selected,
                        choose(truth[i]),
                        endpoints.index(max(endpoints)),
                        fits[i ^ 1].selected,
                    )
                    extra = checked_payoff(task, start, fit.extra[start:end])
                    rows.append((*[endpoints[j] for j in ids], extra))
                yield (source, budget, task, start), fits, rows, agreements


def exact(removed, added):
    """Two-sided conditional sign test, including the case of no discordant events."""
    n = removed + added
    k = min(removed, added)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def flips(changes):
    """Count the exact two-sided tail when exchanging paired assignments with one or two discordant losses."""
    singles = sum(abs(x) == 1 for x in changes)
    doubles = sum(abs(x) == 2 for x in changes)
    require(all(abs(x) <= 2 for x in changes), "invalid cluster")
    limit = (singles + 2 * doubles - abs(sum(changes))) // 2
    partial = [1]
    for j in range(1, singles + 1):
        partial.append(partial[-1] + math.comb(singles, j))
    count = sum(
        math.comb(doubles, i) * partial[min(singles, limit - 2 * i)]
        for i in range(min(doubles, limit // 2) + 1)
    )
    return min(1.0, 2 * count / 2 ** (singles + doubles))


def error(observations, swapped):
    """Exchanging adjacent indices couples each pair of fits."""
    if swapped:
        observations = [
            (a + b) / 2
            for a, b in zip(observations[::2], observations[1::2], strict=True)
        ]
    return st.stdev(observations) / math.sqrt(len(observations))


def inference(primary):
    require(len(primary) == 36, "wrong correction family")
    yields = [v for _, v in primary]
    draws = 262144
    tail = int(stats.ALPHA * draws)
    denom = len(yields[0]) * stats.SCALE
    yield (
        *GROUP,
        "n",
        "mean",
        "a",
        "b",
        "normal_low",
        "normal_high",
        "boot_low",
        "boot_high",
        *SIDES,
        "forward_upper",
        "reverse_upper",
        "verdict",
    )
    for (key, delta), samples in zip(
        primary, stats.resampled(yields, draws, 9254), strict=True
    ):
        samples.sort()
        limits = samples[tail] / denom, samples[-1 - tail] / denom
        yield *key, *stats.verdict(delta, limits)


def summarize(folder, roots, selected):
    matrix = [(*INDEX, "method", "n", "return", "se", "top_hits")]
    selection = [
        (
            *INDEX,
            *CANDIDATES,
            "sample_source_match",
            "sample_source_pairs",
            "sample_target_match",
            "sample_target_pairs",
            "source_target_match",
            "source_target_pairs",
        )
    ]
    descriptive = [(*GROUP, "n", "mean", "se", *SIDES)]
    mitigation = [
        (
            *INDEX,
            "n",
            "uniform_severe",
            "select_severe",
            "removed",
            "added",
            "removed_single",
            "removed_fixed",
            "swapped_severe",
            "p",
            "adjusted",
            "swap_p",
            "swap_adjusted",
        )
    ]
    cases = [(*GROUP, "panel", "index", "minimum", "selected")]
    primary = []
    for key, fits, rows, agreements in blind(folder, roots, selected):
        source, _, task, start = key
        n = len(rows)
        for j, method in enumerate(METHODS):
            scores = [row[j] for row in rows]
            top = sum(row[5] - row[j] <= 1e-10 for row in rows) if j != 7 else "-"
            matrix.append(
                (
                    *key,
                    method,
                    n,
                    st.fmean(scores),
                    error(scores, method == "swapped"),
                    top,
                )
            )
        selection.append(
            (*key, *(sum(f.selected == i for f in fits) for i in range(3)), *agreements)
        )
        for a, b in (*COMPARISONS, (0, 1), (3, 6), (4, 0), (5, 0), (3, 7), (7, 0)):
            delta = [row[a] - row[b] for row in rows]
            label = (*key, METHODS[a], METHODS[b])
            descriptive.append(
                (
                    *label,
                    n,
                    st.fmean(delta),
                    error(delta, b == 6),
                    *stats.sides(delta),
                )
            )
            if (
                start == 0
                and (a, b) in COMPARISONS
                and (task != source or (a, b) == (3, 0))
            ):
                primary.append((label, delta))
                index = delta.index(min(delta))
                fit = fits[index]
                cases.append(
                    (
                        *label,
                        fit.job.panel,
                        fit.job.index,
                        delta[index],
                        CANDIDATES[fit.selected],
                    )
                )
        if start == 0 and task != source:
            before = {
                i for i, row in enumerate(rows) if row[0] - row[2] <= -stats.SEVERE
            }
            after = {
                i for i, row in enumerate(rows) if row[3] - row[2] <= -stats.SEVERE
            }
            removed, added = len(before - after), len(after - before)
            fell_back = sum(fits[i].selected == 2 for i in before - after)
            swapped = {
                i for i, row in enumerate(rows) if row[6] - row[2] <= -stats.SEVERE
            }
            changes = [int(i in swapped) - int(i in after) for i in range(n)]
            clusters = [x + y for x, y in zip(changes[::2], changes[1::2], strict=True)]
            swap_p = flips(clusters)
            p = exact(removed, added)
            mitigation.append(
                (
                    *key,
                    n,
                    len(before),
                    len(after),
                    removed,
                    added,
                    fell_back,
                    removed - fell_back,
                    len(swapped),
                    format(p, ".10g"),
                    format(min(1.0, 8 * p), ".10g"),
                    format(swap_p, ".10g"),
                    format(min(1.0, 8 * swap_p), ".10g"),
                )
            )
    return {
        "matrix.tsv": text(matrix),
        "selection.tsv": text(selection),
        "descriptive.tsv": text(descriptive),
        "contrasts.tsv": text(inference(primary)),
        "mitigation.tsv": text(mitigation),
        "cases.tsv": text(cases),
    }


def payload(folder, seed_file):
    env = json.loads((folder / "environment.json").read_text())
    require(
        env["source_sha256"] == panel.fingerprint()
        and env["seed_sha256"] == digest(seed_file),
        "wrong source or seeds",
    )
    require(
        env["selection_sha256"] == digest(folder / "selected.tsv"),
        "wrong selection digest",
    )
    require(
        set(env["panels"]) == set(PANELS) and env["jobs"] == 1, "wrong panel metadata"
    )
    require(
        all(
            env[k]
            for k in (
                "arch",
                "processor",
                "system",
                "compiler",
                "python",
                "flags",
                "contention",
                "synchronization",
            )
        ),
        "missing environment details",
    )
    yield "panel", "bytes", "sha256"
    for name, info in env["panels"].items():
        timings = info["stage_ns"]
        require(
            set(timings) == set(panel.TIMINGS)
            and all(isinstance(v, int) and v >= 0 for v in timings.values()),
            "invalid stage timing",
        )
        require(
            (timings["extension"] == 0) == (name == "development"),
            "unexpected extension cost",
        )
        path = folder / f"{name}.bin.gz"
        require(
            info["sha256"] == digest(path) and info["seconds"] > 0,
            "compressed input mismatch",
        )
        if name != "development":
            require(
                info["selection_sha256"] == env["selection_sha256"], "unlocked controls"
            )
        h = hashlib.sha256()
        size = 0
        with gzip.open(path, "rb") as file:
            while block := file.read(1024**2):
                h.update(block)
                size += len(block)
        require(
            info["bytes"] == size and info["payload_sha256"] == h.hexdigest(),
            "payload mismatch",
        )
        yield name, size, h.hexdigest()


def costs():
    """Counts per budget. The paired rows include the extra training branch, which reuses the calibration samples."""
    yield (
        "budget",
        "profile",
        "updates",
        "transitions",
        "training_rows",
        "target_rows",
        "ranking_rows",
        "policy_backups",
        "offline_rows",
    )
    for t in panel.BUDGETS:
        for profile, extra, candidates, offline in (
            ("development", 0, 16, 0),
            ("validation", 7, 3, 30),
            ("blind", 7, 3, 3 * 24 + 54),
            ("single", 0, 0, 0),
            ("fixed", 0, 0, 0),
            ("uniform", 0, 0, 0),
            ("select", 0, 3, 0),
            ("extended", 7, 0, 0),
        ):
            draws = 90 * t + (630 if extra or candidates else 0)
            yield (
                t,
                profile,
                t + extra,
                draws,
                (t + extra) * 30,
                20 * (1 + t // 28),
                candidates * 30,
                candidates * 210,
                offline,
            )


def timings(folder):
    env = json.loads((folder / "environment.json").read_text())
    yield "panel", "seconds", *panel.TIMINGS
    for key in PANELS:
        row = env["panels"][key]
        yield key, row["seconds"], *(row["stage_ns"][k] / 1e9 for k in panel.TIMINGS)


def report(folder, retrained=False, export=None):
    missing = [name for name in FILES if not (folder / name).is_file()]
    require(not missing, f"missing transfer records {missing}")
    tables = {}
    if not retrained:
        tables["records.sha256"] = panel.manifest(folder, FILES)
        if export is None:
            require(
                tables["records.sha256"] == (HERE / "records.sha256").read_text(),
                "different archive",
            )
    seed_file = HERE / "seeds.tsv"
    tables["payload.tsv"] = text(payload(folder, seed_file))
    tables["costs.tsv"] = text(costs())
    if not retrained:
        tables["timings.tsv"] = text(timings(folder))
    roots = panel.roots(seed_file)
    selected, tables["development.tsv"] = development(folder, roots["development"])
    tables["selected.tsv"] = controls(selected)
    require(
        tables["selected.tsv"] == (folder / "selected.tsv").read_text(),
        "controls mismatch",
    )
    tables["validation.tsv"] = validation(folder, roots["validation"], selected)
    tables.update(summarize(folder, roots, selected))
    for name, contents in tables.items():
        if export is None:
            require(
                contents == (HERE / name).read_text(), f"changed transfer table {name}"
            )
        else:
            export.mkdir(exist_ok=True)
            with (export / name).open("x") as file:
                file.write(contents)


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
        "Transfer tables exported."
        if args.export
        else "Transfer observations and tables verified."
    )


if __name__ == "__main__":
    main()
