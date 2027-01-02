# usage: review.py (--select [--source DIR] | --jobs PANEL | --records DIR | --fresh DIR)
"""Verify paid decisions, drift labels, risk, and all six registered tests."""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import policy
from plan import DRAWS, digest, require
from selection import prior, select
from study import (
    COUNTS,
    HERE,
    METHODS,
    REPLAY,
    RULES,
    SCENARIOS,
    jobs,
    read,
    registration,
)

mean = statistics.fmean


def costs(panel, group, name):
    n = len(group)
    visits = (0 if name == "zero" else 64 if name in REPLAY else 128) * n

    def us(key):
        return mean(p.timing[key] for p in group) / 1000

    common = us("common") if name in RULES else 0
    decision = us(name) if name in RULES else 0
    table = n * us("table") if name in RULES else 0
    base = us("zero" if name == "zero" else "w8")
    readout = 0 if name == "zero" else us("readout")
    times = [base, readout, common, decision, base + common + decision, table]
    return [
        panel,
        name,
        n,
        n * DRAWS["contracts"],
        n * 8,
        visits,
        n * 8 + visits,
        sum(p.excluded[int(name in REPLAY)] for p in group) if name != "zero" else 0,
        us("fit"),
        *(["-"] * 6 if name in REPLAY else times),
    ]


def values(pool, scenario, name):
    return tuple(
        truth[i]
        for truth, i in zip(pool.truth[scenario], pool.actions[name], strict=True)
    )


def summarize(scenario, panel, group):
    n = len(group)
    results = {name: [values(p, scenario, name) for p in group] for name in METHODS}
    peaks = [max(menu) for p in group for menu in p.truth[scenario]]
    gains = {}
    risk = {}
    rows = []
    for name in METHODS:
        flat = [x for cases in results[name] for x in cases]
        regret = [best - x for best, x in zip(peaks, flat, strict=True)]
        forbidden = sum(p.safe[name] < policy.LIMIT for p in group)
        predicted = 1 - sum(p.safe[name] for p in group) / (n * policy.FULL)
        rows.append(
            [
                scenario,
                panel,
                name,
                n,
                mean(flat),
                mean(regret),
                sum(x <= 1e-9 for x in regret),
                sum(x > 0.5 for x in regret),
                max(regret),
                predicted,
                forbidden,
            ]
        )
    paired = []
    comparisons = [(x, "zero") for x in METHODS if x != "zero"]
    comparisons.extend(("shared", x) for x in METHODS if x not in ("shared", "zero"))
    for name, other in comparisons:
        delta = []
        severe = benefit = affected = up = changed = different = wins = losses = 0
        worst = (0, "-", -1, -1, -1, -1)
        for pool, a, b in zip(group, results[name], results[other], strict=True):
            diff = [x - y for x, y in zip(a, b, strict=True)]
            delta.append(mean(diff))
            affected += min(diff) < -0.5
            up += max(diff) > 0.5
            changed += pool.actions[name] != pool.actions[other]
            for i, x in enumerate(diff):
                severe += x < -0.5
                benefit += x > 0.5
                wins += x > 0
                losses += x < 0
                j = pool.actions[name][i]
                k = pool.actions[other][i]
                different += j != k
                if -x > worst[0]:
                    worst = (-x, pool.panel, pool.index, i, j, k)
        gains[name, other] = delta
        risk[name, other] = affected
        paired.append(
            [
                scenario,
                panel,
                name,
                other,
                n,
                mean(delta),
                sum(d != 0 for d in delta),
                changed,
                different,
                wins,
                losses,
                severe,
                benefit,
                affected,
                up,
                affected / n,
                prior.prior.upper(affected, n, prior.ALPHA),
                *worst,
            ]
        )
    return rows, paired, gains, risk


def tests(scenario, panel, gains, risk, control):
    zero = gains["shared", "zero"]
    search = gains["search", "zero"]
    kept = mean(zero) / mean(search) if mean(search) > 0 else "-"
    half = [a - 0.5 * b for a, b in zip(zero, search, strict=True)]
    for key, name, series, margin in (
        ("1", "zero", zero, None),
        ("2a", "zero", zero, 0.005),
        ("2b", "half-gain", half, 0),
        ("3", control, gains["shared", control], 0),
    ):
        detail = prior.test(series, risk["shared", "zero"], margin)
        if margin is not None and min(series) == max(series):
            detail[4:6] = [0, 0]
        yield [
            scenario,
            panel,
            key,
            name,
            *detail[:7],
            sum(x != 0 for x in series),
            kept,
        ]


def verdict(text):
    rows = list(csv.DictReader(text.splitlines(), delimiter="\t"))
    require(len(rows) == 24, "test count")
    return {
        scenario: [
            all(
                r["pass" if r["panel"] == "both" else "direction"] == "1"
                for r in rows
                if r["scenario"] == scenario and r["test"].startswith(k)
            )
            for k in "123"
        ]
        for scenario in SCENARIOS
    }


def mechanism(group, gains, scenario, panel):
    for control in ("greedy", "price"):
        d = gains["shared", control]
        actual = mean(d)
        se = statistics.stdev(d) / len(group) ** 0.5
        half = statistics.NormalDist().inv_cdf(0.975) * se
        scale = 1 if scenario == "stable" else 31 / 32
        predicted = (
            mean(p.predicted["shared"][0] - p.predicted[control][0] for p in group)
            * scale
            * 9
            / (850 * 8)
        )
        charges = [
            mean(p.predicted[k][1] for p in group) / 10_000 for k in ("shared", control)
        ]
        yield [
            scenario,
            panel,
            control,
            len(group),
            sum(p.actions["shared"] != p.actions[control] for p in group),
            *charges,
            predicted,
            actual,
            actual - half if se else "-",
            actual + half if se else "-",
        ]


def tables(data, control):
    gaps = []
    costs_out, quality, paired, checks = [], [], [], []
    for p in (*COUNTS, "both"):
        group = data[p] if p != "both" else data["blind-a"] + data["blind-b"]
        costs_out.extend(costs(p, group, name) for name in METHODS)
        for scenario in SCENARIOS:
            q, pairs, gains, risk = summarize(scenario, p, group)
            quality.extend(q)
            paired.extend(pairs)
            checks.extend(tests(scenario, p, gains, risk, control))
            gaps.extend(mechanism(group, gains, scenario, p))
    return {
        "mechanism.tsv": prior.render(
            "scenario panel control pools changed shared_sum control_sum predicted_gap actual_gap lower upper",
            gaps,
        ),
        "costs.tsv": prior.render(
            "panel method pools shared_draws initial visits rows omitted_fallback fit_us search_us readout_us evidence_us choice_us decision_us table_us",
            costs_out,
        ),
        "quality.tsv": prior.render(
            "scenario panel method pools return regret hits over_half worst predicted above",
            quality,
        ),
        "paired.tsv": prior.render(
            "scenario panel method control pools gain nonzero changed switches wins losses severe large_gains affected helped observed upper worst panel_id pool slot played alternative",
            paired,
        ),
        "tests.tsv": prior.render(
            "scenario panel test control metric value bound margin direction pass with_extra_loss nonzero retention",
            checks,
        ),
    }


def audit(directory, salts, controls, control, output, fresh):
    signature = hashlib.sha256()
    paths = {p: directory / (p + ".tsv.gz") for p in COUNTS}
    for path in paths.values():
        require(path.is_file(), f"missing panel at {path}")
    data = {
        p: list(read(path, jobs(salts, p), controls, signature))
        for p, path in paths.items()
    }
    results = tables(data, control)
    results["decisions.sha256"] = signature.hexdigest() + "\n"
    if not fresh:
        results["records.sha256"] = "".join(
            f"{digest(path.read_bytes())}  {path.name}\n" for path in paths.values()
        )
    for name, text in results.items():
        if output:
            require(not fresh, "cannot replace historical clocks")
            with (output / name).open("x") as stream:
                stream.write(text)
        else:
            expected = (HERE / name).read_text()
            require(
                prior.before.stable(text) == prior.before.stable(expected)
                if fresh and name == "costs.tsv"
                else text == expected,
                f"changed {name}",
            )
    print("Verified non-clock results" if fresh else "Verified records and timings")
    print(verdict(results["tests.tsv"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--write-to", type=Path)
    parser.add_argument("--source", type=Path)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--select", action="store_true")
    options.add_argument("--jobs", choices=COUNTS)
    options.add_argument("--records", type=Path)
    options.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    if args.select:
        print(select(args.source)[2], end="")
    else:
        salts = json.loads(args.seeds.read_text())
        require(
            registration(salts) == json.loads((HERE / "registration.json").read_text()),
            "changed registration",
        )
        controls, control, selection = select(args.source)
        require(
            selection == (HERE / "selected.tsv").read_text(), "fixed controls changed"
        )
        if args.jobs:
            for item in jobs(salts, args.jobs):
                print(*item, controls["cap"], controls["price"], sep="\t")
        else:
            audit(
                args.records or args.fresh,
                salts,
                controls,
                control,
                args.write_to,
                bool(args.fresh),
            )
