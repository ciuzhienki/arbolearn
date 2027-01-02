# usage: review.py (--jobs PANEL | --records DIR [--select] | --fresh DIR)
"""Audit fixed coverage and sparse allocation on fresh or recorded panels."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import samples
from generalize import review as before
from plan import DRAWS, digest, require, sources
from priors import design
from samples import FIXED, HERE, MATCHED, METHODS

prior = samples.panels.prior
COUNTS = {"dev": 256, "validation": 256, "blind-a": 2048, "blind-b": 2048}
ALPHA = 0.05 / 6
Z = statistics.NormalDist().inv_cdf(1 - ALPHA)
render = prior.render


def jobs(salts, panel):
    for i in range(COUNTS[panel]):
        yield panel, i, int(digest(f"ties:{salts[panel]}:{i}".encode())[:16], 16)


def registration(salts):
    require(set(salts) == set(COUNTS) and len(set(salts.values())) == 4, "panel salts")
    for s in salts.values():
        require(len(s) == 64 and bytes.fromhex(s).hex() == s, "invalid salt")
    known = set()
    for module in (
        prior.plan,
        prior.run,
        prior,
        samples.panels.previous,
        before,
        design,
    ):
        old = json.loads((module.HERE / "seeds.json").read_text())
        if module is before:
            require(
                before.registration(old)
                == json.loads((module.HERE / "registration.json").read_text()),
                "source tree changed",
            )
            items = (
                x
                for p in old
                for x in module.tasks(old, p, "1" if p.startswith("blind") else "-")
            )
        elif module in (prior, samples.panels.previous):
            items = module.jobs(old)
        else:
            items = (x for p in old for x in module.jobs(old, p))
        known.update(x[2] for x in items)
    for p in COUNTS:
        for _, _, seed in jobs(salts, p):
            require(seed not in known, "duplicate seed")
            known.add(seed)
    return {
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "seed_sha256": {p: digest(s.encode()) for p, s in salts.items()},
        "sources": sources(
            [
                before.HERE / "registration.json",
                before.HERE / "seeds.json",
                before.HERE / "panels.py",
                samples.panels.previous.HERE / "decision.py",
                design.HERE / "design.py",
                design.HERE / "seeds.json",
                HERE.parent / "src/tasks.rs",
                *(
                    HERE / name
                    for name in (
                        "build.py",
                        "main.rs",
                        "samples.py",
                        "review.py",
                        "test_ties.py",
                    )
                ),
            ]
        ),
    }


def average(group, name):
    return statistics.fmean(statistics.fmean(x.arms[name].regret) for x in group)


def select(dev, validation):
    a, b = ({name: average(pool, name) for name in FIXED} for pool in (dev, validation))
    finalists = sorted(FIXED, key=lambda name: (a[name], int(name[1:])))[:2]
    winner = min(finalists, key=lambda name: (b[name], int(name[1:])))
    return winner, render(
        "method dev validation finalist selected",
        [
            [name, a[name], b[name], int(name in finalists), int(name == winner)]
            for name in FIXED
        ],
    )


def cost(panel, group, name):
    n = len(group)
    reps = [p.arms[name] for p in group]
    losses = [r for arm in reps for r in arm.regret]
    visits = sum(2 * sum(r.widths) for r in reps)
    sparse = name in MATCHED or name in {"ties", "single", "stand"}
    return [
        panel,
        name,
        n,
        average(group, name),
        sum(x.coverage for x in reps),
        sum(d <= 1e-9 for d in losses),
        sum(d > 0.5 for d in losses),
        max(losses),
        sum(x.widths.count(0) for x in reps),
        visits,
        visits + 8 * n,
        (16 if name in {"single", "stand"} else 32) * n - visits if sparse else "-",
        *(
            statistics.fmean(getattr(x, k) for x in reps) / 1000
            for k in ("ns", "assign", "readout")
        ),
        sum(x.table for x in group) / 1000 if name == "value" else 0,
        DRAWS["contracts"] * n,
        statistics.fmean(x.fit for x in group) / 1000,
    ]


def compare(group, name, control):
    gains = []
    wins = losses = bad = events = swaps = changed = 0
    worst = (0, "-", -1, -1, -1, -1)
    for pool in group:
        a, b = pool.arms[name], pool.arms[control]
        delta = [y - x for x, y in zip(a.regret, b.regret, strict=True)]
        gains.append(statistics.fmean(delta))
        events += min(delta) < -0.5
        swaps += a.widths != b.widths
        changed += a.chosen != b.chosen
        for i, d in enumerate(delta):
            wins += d > 1e-9
            losses += d < -1e-9
            bad += d < -0.5
            if -d > worst[0]:
                worst = (-d, pool.panel, pool.index, i, a.chosen[i], b.chosen[i])
    return (
        gains,
        events,
        [
            len(gains),
            statistics.fmean(gains),
            sum(x != 0 for x in gains),
            swaps,
            changed,
            wins,
            losses,
            bad,
            events,
            *worst,
        ],
    )


def test(gains, events, margin):
    n = len(gains)
    if margin is None:
        value = events / n
        limit = prior.upper(events, n, ALPHA)
        return [
            "risk",
            value,
            limit,
            0.05,
            int(value < 0.05),
            int(limit < 0.05),
            "-",
            "-",
        ]
    mean = statistics.fmean(gains)
    se = statistics.stdev(gains) / math.sqrt(n)
    low = mean - Z * se if se else -math.inf
    return [
        "gain",
        mean,
        low,
        margin,
        int(mean > margin),
        int(low > margin),
        (math.fsum(gains) - 9) / (n + 1),
        mean - 18 * math.sqrt(math.log(1 / ALPHA) / (2 * n)),
    ]


def activity(panel, group, name):
    arms = [p.arms[name] for p in group]
    active = [
        (x, i)
        for x, a in zip(group, arms, strict=True)
        for i, k in enumerate(a.widths)
        if k
    ]
    delta = [x.arms["zero"].regret[i] - x.arms[name].regret[i] for x, i in active]
    return [
        panel,
        name,
        len(active),
        sum(x.ties[i] > 2 for x, i in active),
        sum(x.outside[i] for x, i in active),
        sum(x.arms["zero"].chosen[i] != x.arms[name].chosen[i] for x, i in active),
        statistics.fmean(delta) if delta else "-",
        sum(d < -0.5 for d in delta),
        statistics.fmean(y for x in group for y in x.full),
    ]


def guard(gaps):
    n = len(gaps)
    k = sum(d > 0 for d in gaps)
    h = sum(d > 0.01 - 1e-15 for d in gaps)
    u = prior.upper(k, n, ALPHA / 2)
    v = prior.upper(h, n, ALPHA / 2)
    return [statistics.fmean(gaps), k, h, u, v, 0.01 * u + (samples.RANGE - 0.01) * v]


def counterfactual(panel, group, name):
    delta = [
        tuple(x - y for x, y in zip(p.arms["zero"].regret, p.replay[name], strict=True))
        for p in group
    ]
    return [
        panel,
        name,
        statistics.fmean(x for p in group for x in p.replay[name]),
        sum(y <= 1e-9 for p in group for y in p.replay[name]),
        sum(x < -0.5 for r in delta for x in r),
        sum(min(r) < -0.5 for r in delta),
        -min(min(r) for r in delta),
        sum(
            a != b
            for p in group
            for a, b in zip(p.arms[name].regret, p.replay[name], strict=True)
        ),
    ]


def tables(data, winner):
    costs, pairs, tests, active = [], [], [], []
    safeguards, replay = [], []
    contrasts = [
        ("low", "perfect", 0),
        ("low", "value", -0.001),
        ("low", "zero", None),
        ("value", "zero", None),
        ("low", winner, -0.005),
        ("low", winner, None),
    ]
    for p in (*COUNTS, "both"):
        group = data[p] if p != "both" else data["blind-a"] + data["blind-b"]
        for name in METHODS:
            costs.append(cost(p, group, name))
            if name in MATCHED or name == "ties":
                active.append(activity(p, group, name))
        if p in ("dev", "validation"):
            continue
        for name in group[0].replay:
            replay.append(counterfactual(p, group, name))
        checks = guard([x.gap for x in group])
        safeguards.append([p, len(group), *checks, sum(x.split for x in group)])
        ids = [("low", x) for x in METHODS if x != "low"] + [
            (x, "zero") for x in METHODS if x not in {"low", "zero"}
        ]
        ids.extend([("single", "stand"), ("single", "one"), ("single", winner)])
        observations = {}
        for name, base in ids:
            gains, events, stats = compare(group, name, base)
            observations[name, base] = (gains, events)
            pairs.append([p, name, base, *stats])
        for i, (name, base, margin) in enumerate(contrasts, 1):
            result = test(*observations[name, base], margin)
            if i == 2:
                result[4] *= int(statistics.stdev(observations[name, base][0]) > 0)
                if p == "both":
                    result[5] *= int(checks[-1] < 0.001)
            tests.append([p, i, name, base, *result])
    return {
        "guard.tsv": render(
            "panel pools conditional_gap positive above_cent upper_positive upper_cent gap_upper split_priors",
            safeguards,
        ),
        "replay.tsv": render(
            "panel policy regret hits severe affected worst changed", replay
        ),
        "costs.tsv": render(
            "panel method pools regret covered hits over_half worst skipped visits rows unused total_us schedule_us readout_us table_us shared_draws fit_us",
            costs,
        ),
        "paired.tsv": render(
            "panel method control pools gain nonzero different_plans different_actions wins losses severe affected worst panel_id pool slot played alternative",
            pairs,
        ),
        "tests.tsv": render(
            "panel test method control metric value bound margin direction pass with_extra_loss bounded_lcb",
            tests,
        ),
        "active.tsv": render(
            "panel method searches wide_ties outside switches gain_per_search severe full_regret",
            active,
        ),
    }


def verdict(text):
    rows = list(csv.DictReader(text.splitlines(), delimiter="\t"))
    require(len(rows) == 18, "test count")
    passed = [
        all(
            x["pass" if x["panel"] == "both" else "direction"] == "1"
            for x in rows
            if x["test"] == str(i)
        )
        for i in range(1, 7)
    ]
    local = all(passed[:3])
    return {
        "local": local,
        "value_risk": passed[3],
        "replace": local and all(passed[4:]),
    }


def audit(directory, salts, select_only, output, fresh):
    signature = hashlib.sha256()

    def collect(p):
        return list(samples.read(directory / f"{p}.tsv.gz", jobs(salts, p), signature))

    data = {p: collect(p) for p in ("dev", "validation")}
    winner, selection = select(data["dev"], data["validation"])
    if select_only:
        return selection
    require(selection == (HERE / "selected.tsv").read_text(), "changed fixed winner")
    for p in ("blind-a", "blind-b"):
        data[p] = collect(p)
    results = tables(data, winner)
    results["decisions.sha256"] = signature.hexdigest() + "\n"
    if not fresh:
        results["records.sha256"] = "".join(
            f"{digest((directory / (p + '.tsv.gz')).read_bytes())}  {p}.tsv.gz\n"
            for p in COUNTS
        )
    for name, text in results.items():
        if output:
            require(not fresh, "cannot write replay as historical results")
            with (output / name).open("x") as stream:
                stream.write(text)
        else:
            expected = (HERE / name).read_text()
            require(
                before.stable(text) == before.stable(expected)
                if fresh and name == "costs.tsv"
                else text == expected,
                f"changed {name}",
            )
    print(
        "Verified all non-clock results"
        if fresh
        else "Verified full recordings and clocks"
    )
    print(verdict(results["tests.tsv"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--write-to", type=Path)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--selection-records", type=Path)
    m = parser.add_mutually_exclusive_group(required=True)
    m.add_argument("--jobs", choices=COUNTS)
    m.add_argument("--records", type=Path)
    m.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    salts = json.loads(args.seeds.read_text())
    require(
        registration(salts) == json.loads((HERE / "registration.json").read_text()),
        "changed registration",
    )
    if args.jobs:
        if args.jobs.startswith("blind"):
            require(args.selection_records is not None, "need both source panels")
            selection = audit(args.selection_records, salts, True, None, False)
            require(
                selection == (HERE / "selected.tsv").read_text(),
                "fixed winner mismatch",
            )
        for item in jobs(salts, args.jobs):
            print(*item, sep="\t")
    else:
        output = audit(
            args.records or args.fresh,
            salts,
            args.select,
            args.write_to,
            bool(args.fresh),
        )
        if args.select:
            print(output, end="")
