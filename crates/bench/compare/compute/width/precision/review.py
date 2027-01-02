# usage: review.py (--jobs PANEL | --records DIR [--select] | --fresh DIR)
"""Verify the precision transfer study and reproduce all paired comparisons."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import allocation as a
from plan import digest, require
from verify import (
    BLIND,
    COUNTS,
    HERE,
    jobs,
    mean,
    prior,
    read,
    registration,
    regret,
    select,
)

clock = prior.samples.panels.previous
render = prior.render


def costs(panel, group, name):
    runs = [p.arms[name] for p in group]
    n = len(group)
    visits = sum(2 * sum(r.widths) for r in runs)
    budget = (
        0 if name == "zero" else 64 if name == "full" else 16 if name in a.LOW else 32
    )
    covered = hits = 0
    for p, d in zip(group, runs, strict=True):
        for m, q, w, j in zip(p.rows, p.labels, d.widths, d.actions, strict=True):
            best = max(q)
            covered += any(q[i] == best for i in m.order[: w or 1])
            hits += q[j] == best
    return [
        panel,
        name,
        n,
        regret(group, name),
        covered,
        hits,
        sum(d.widths.count(0) for d in runs),
        sum(p.samples for p in group),
        sum(p.samples - 4096 for p in group)
        if name == "zero"
        else sum(p.samples for p in group),
        n * 8,
        visits,
        8 * n + visits,
        budget * n - visits,
        1 - sum(d.survival for d in runs) / (a.policy.FULL * n),
        *(
            mean(getattr(d, key) for d in runs) / 1000
            for key in ("ns", "assign", "guard")
        ),
        mean(p.fit for p in group) / 1000,
        sum(p.table for p in group) / 1000 if name != "zero" else 0,
    ]


def compare(panel, group, name, control):
    gains = []
    different = changed = replaced = switches = affected = helped = severe = large = (
        wins
    ) = losses = 0
    worst = (0, "-", -1, -1, -1, -1)
    for p in group:
        x, y = p.arms[name], p.arms[control]
        different += x.widths != y.widths
        changed += x.actions != y.actions
        replaced += sum(
            k > 0 and not h for k, h in zip(x.widths, y.widths, strict=True)
        )
        delta = []
        for i, (q, a1, a2) in enumerate(
            zip(p.labels, x.actions, y.actions, strict=True)
        ):
            switches += a1 != a2
            d = q[a1] - q[a2]
            delta.append(d)
            severe += d < -0.5
            large += d > 0.5
            wins += d > 0
            losses += d < 0
            if -d > worst[0]:
                worst = (-d, p.panel, p.index, i, a1, a2)
        gains.append(mean(delta))
        affected += min(delta) < -0.5
        helped += max(delta) > 0.5
    n = len(group)
    center = mean(gains)
    se = statistics.stdev(gains) / math.sqrt(n)
    return (
        gains,
        affected,
        [
            panel,
            name,
            control,
            n,
            center,
            center - 1.96 * se if se else "-",
            center + 1.96 * se if se else "-",
            different,
            replaced,
            changed,
            switches,
            wins,
            losses,
            severe,
            large,
            affected,
            helped,
            affected / n,
            prior.prior.upper(affected, n, prior.ALPHA),
            affected / changed if changed else "-",
            *worst,
        ],
    )


def association(panel, group, name):
    bins = {"all": []}
    for p in group:
        arm = p.arms[name]
        for i, m in enumerate(p.rows):
            if not arm.widths[i]:
                continue
            q = p.labels[i]
            base = q[m.order[0]]
            record = (
                m.score / 1e6,
                q[arm.candidates[i]] - base,
                q[arm.actions[i]] - base,
            )
            bins.setdefault(m.n, []).append(record)
            bins["all"].append(record)
    for k, items in bins.items():
        if not items:
            continue
        scores, gross, net = zip(*items, strict=True)

        def corr(x, scores=scores):
            if min(scores) == max(scores) or min(x) == max(x):
                return "-"
            return statistics.correlation(scores, x)

        proposed = sum(x != 0 for x in gross)
        kept = sum(x != 0 for x in net)
        yield [
            panel,
            name,
            k,
            len(items),
            proposed,
            kept,
            (proposed - kept) / proposed if proposed else "-",
            mean(scores),
            mean(gross),
            mean(net),
            corr(gross),
            corr(net),
        ]


def timing(panel, group, control):
    parts = {}
    for p in group:
        delta = (p.arms[control].ns - p.arms["score"].ns) / 1000
        parts.setdefault(p.panel, []).append(delta)
    require(all(len(x) % 12 == 0 for x in parts.values()), "incomplete timing block")
    blocks = [
        [mean(x[i : i + 12]) for i in range(0, len(x), 12)] for x in parts.values()
    ]
    mu, lower, _ = clock.timing(blocks, 4)
    return [
        panel,
        control,
        len(group),
        len(group) // 12,
        mu,
        lower,
        clock.timing(blocks, 0)[1],
        clock.timing(blocks, 16)[1],
    ]


def tables(data, fixed):
    metrics = []
    pairs = []
    times = []
    tests = []
    assoc = []
    for p in (*COUNTS, "both"):
        group = data[p] if p != "both" else data["blind-a"] + data["blind-b"]
        main = p not in a.SOURCES
        names = a.METHODS if main else a.METHODS[:8]
        metrics.extend(costs(p, group, name) for name in names)
        for name in ("score", "full", "count", "save") if main else ("score", "full"):
            assoc.extend(association(p, group, name))
        if not main:
            continue
        contrasts = [("score", k) for k in names if k != "score"]
        contrasts += [(k, "zero") for k in names if k not in ("score", "zero")]
        contrasts += [("count", k) for k in (*a.FIXED, "random")]
        contrasts += [("save", k) for k in ("shift", *a.LOW, "count")]
        refs = {}
        for name, other in contrasts:
            gains, risk, row = compare(p, group, name, other)
            pairs.append(row)
            if name == "score":
                refs[other] = gains, risk
        for key, name in [(1, k) for k in a.FIXED] + [
            (2, "random"),
            (3, "count"),
            (4, "zero"),
            (5, "zero"),
        ]:
            gains, risk = refs[name]
            check = prior.test(gains, risk, None if key == 5 else 0)
            if key != 5 and min(gains) == max(gains):
                check[4:6] = [0, 0]
            tests.append([p, key, name, *check[:7], sum(x != 0 for x in gains)])
        times.append(timing(p, group, fixed))
    return {
        "costs.tsv": render(
            "panel rule pools regret covered hits skipped shared_draws fit_draws initial visits rows unused predicted decision_us schedule_us guard_us fit_us table_us",
            metrics,
        ),
        "paired.tsv": render(
            "panel rule base pools gain lower upper different_plans new_menus changed_pools changed_menus wins losses severe large affected helped risk risk_upper active_risk worst panel_id pool menu played alternative",
            pairs,
        ),
        "tests.tsv": render(
            "panel test base metric value bound margin direction pass with_extra_loss nonzero",
            tests,
        ),
        "timing.tsv": render(
            "panel fixed pools blocks saving_us lower_us lag0_us lag16_us", times
        ),
        "association.tsv": render(
            "panel rule n searched proposed kept rejection score gain_before gain_after r_before r_after",
            assoc,
        ),
    }


def verdict(results):
    checks, times = (
        [*csv.DictReader(results[name].splitlines(), delimiter="\t")]
        for name in ("tests.tsv", "timing.tsv")
    )
    require(len(checks) == 21 and len(times) == 3, "gate count")
    passed = [
        all(
            r["pass" if r["panel"] == "both" else "direction"] == "1"
            for r in checks
            if r["test"] == str(i)
        )
        for i in range(1, 6)
    ]
    direct = all(float(r["saving_us"]) > 0 for r in times)

    def timed(k):
        return direct and all(float(r[k]) > 0 for r in times if r["panel"] == "both")

    decision = timed("lower_us")
    unstable = decision != timed("lag16_us")
    return {
        "tests": [*passed, decision],
        "lag16_flip": unstable,
        "rows": all(passed),
        "time": all(passed) and decision and not unstable,
    }


def audit(directory, salts, selection_only, output=None, fresh=False):
    signature = hashlib.sha256()

    def collect(p, target):
        return list(
            read(directory / (p + ".tsv.gz"), jobs(salts, p), target, signature)
        )

    data = {p: collect(p, 0) for p in a.SOURCES}
    chosen, selection = select(data)
    if selection_only:
        return selection
    require(selection == (HERE / "selected.tsv").read_text(), "selection changed")
    for p in BLIND:
        data[p] = collect(p, chosen[-1])
    results = tables(data, chosen[0])
    results["decisions.sha256"] = signature.hexdigest() + "\n"
    if not fresh:
        results["records.sha256"] = "".join(
            f"{digest((directory / (p + '.tsv.gz')).read_bytes())}  {p}.tsv.gz\n"
            for p in COUNTS
        )
    for name, text in results.items():
        if output:
            require(not fresh, "cannot replace historical clocks")
            with (output / name).open("x") as f:
                f.write(text)
        else:
            expected = (HERE / name).read_text()
            require(
                prior.before.stable(text) == prior.before.stable(expected)
                if fresh and name in ("costs.tsv", "timing.tsv")
                else text == expected,
                f"changed {name}",
            )
    print(
        "Verified all non-clock results" if fresh else "Verified all records and clocks"
    )
    print("Recorded or replayed tests", verdict(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--selection-records", type=Path)
    parser.add_argument("--write-to", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--jobs", choices=COUNTS)
    modes.add_argument("--records", type=Path)
    modes.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    salts = json.loads(args.seeds.read_text())
    require(
        registration(salts) == json.loads((HERE / "registration.json").read_text()),
        "changed registration",
    )
    if args.jobs:
        target = 0
        if args.jobs in BLIND:
            require(args.selection_records is not None, "both source panels required")
            text = audit(args.selection_records, salts, True)
            require(text == (HERE / "selected.tsv").read_text(), "selection mismatch")
            winners = [
                row["rule"]
                for row in csv.DictReader(text.splitlines(), delimiter="\t")
                if row["selected"] == "1"
            ]
            require(len(winners) == 3, "fixed and savings controls required")
            target = int(winners[-1])
        for job in jobs(salts, args.jobs):
            print(*job, target, sep="\t")
    else:
        require(not (args.fresh and args.select), "selection requires source records")
        result = audit(
            args.records or args.fresh,
            salts,
            args.select,
            args.write_to,
            bool(args.fresh),
        )
        if args.select:
            print(result, end="")
