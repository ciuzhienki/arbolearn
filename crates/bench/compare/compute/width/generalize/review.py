# usage: review.py (--jobs PANEL | --records DIR [--select] | --fresh DIR)
"""Freeze a fixed weight on source data and verify the paired target experiments."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from panels import HERE, LEARNED, MIX, NAMES, previous, prior, read
from plan import DRAWS, digest, require, sources

COUNTS = {"dev": 256, "validation": 256, "blind-a": 4096, "blind-b": 4096}
ALPHA = 0.05 / 24
Z = statistics.NormalDist().inv_cdf(1 - ALPHA)


def tasks(seeds, panel, winner="-"):
    require(
        winner in MIX if panel.startswith("blind-") else winner == "-",
        "missing or unexpected choice",
    )
    for i in range(COUNTS[panel]):
        s = int(digest(f"generalize:{seeds[panel]}:{i}".encode())[:16], 16)
        yield panel, i, s, winner


def registration(seeds):
    require(set(seeds) == set(COUNTS) and len(set(seeds.values())) == 4, "panel salts")
    for s in seeds.values():
        require(len(s) == 64 and bytes.fromhex(s).hex() == s, "salt format")
    known = set()
    for module in (prior.plan, prior.run, prior, previous):
        earlier = json.loads((module.HERE / "seeds.json").read_text())
        if module is previous:
            require(
                previous.registration(earlier)
                == json.loads((previous.HERE / "registration.json").read_text()),
                "changed source inputs",
            )
        items = (
            module.jobs(earlier)
            if module in (prior, previous)
            else [x for p in earlier for x in module.jobs(earlier, p)]
        )
        known.update(job[2] for job in items)
    for p in COUNTS:
        for _, _, seed, _ in tasks(seeds, p, "1" if p.startswith("blind-") else "-"):
            require(seed not in known, "overlap with earlier panel")
            known.add(seed)
    return {
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "seed_sha256": {p: digest(s.encode()) for p, s in seeds.items()},
        "sources": sources(
            [
                previous.HERE / "registration.json",
                previous.HERE / "seeds.json",
                previous.HERE / "decision.py",
                prior.PRIOR / "coefficients.tsv",
                HERE.parent / "src/tasks.rs",
                *(
                    HERE / f
                    for f in (
                        "main.rs",
                        "build.py",
                        "panels.py",
                        "review.py",
                        "test_transfer.py",
                    )
                ),
            ]
        ),
    }


def mean(rows, name):
    return statistics.fmean(statistics.fmean(pool[5][name].regret) for pool in rows)


def select(dev, valid):
    a = {k: mean(dev, k) for k in MIX}
    b = {k: mean(valid, k) for k in MIX}
    finalists = sorted(MIX, key=lambda k: (a[k], k))[:2]
    selected = min(finalists, key=lambda k: (b[k], k))
    table = prior.render(
        "index weight dev_regret validation_regret finalist selected",
        [
            [k, int(k) / 4, a[k], b[k], int(k in finalists), int(k == selected)]
            for k in MIX
        ],
    )
    return selected, table


def estimate(gains, events):
    n = len(gains)
    value = statistics.fmean(gains)
    se = statistics.stdev(gains) / math.sqrt(n)
    p = min(1.0, 12 * math.erfc(value / (math.sqrt(2) * se))) if se else 1.0
    low = value - Z * se if se else -math.inf
    upper = prior.upper(events, n, ALPHA)
    return value, low, p, upper


def compare(rows, name, base):
    changes = []
    wins = losses = events = severe = 0
    worst = (0, "-", -1, -1, -1, -1)
    for panel, index, _, _, _, group, _ in rows:
        method, control = group[name], group[base]
        delta = [a - b for a, b in zip(control.regret, method.regret, strict=True)]
        changes.append(statistics.fmean(delta))
        events += min(delta) < -0.5
        for i, d in enumerate(delta):
            wins += d > 1e-9
            losses += d < -1e-9
            severe += d < -0.5
            if -d > worst[0]:
                worst = (-d, panel, index, i, method.moves[i], control.moves[i])
    avg, lower, p, upper = estimate(changes, events)
    n = len(rows)
    return [
        name,
        base,
        n,
        avg,
        lower,
        p,
        wins,
        losses,
        severe,
        events,
        upper,
        *worst,
        sum(x != 0 for x in changes),
        (math.fsum(changes) - 9) / (n + 1),
        int(avg > 0 and events / n < 0.05),
        int(lower > 0),
        int(upper < 0.05),
        int(lower > 0.005),
        avg - 18 * math.sqrt(math.log(1 / ALPHA) / (2 * n)),
    ]


def cost(panel, g, rows, name):
    n = len(rows)
    arms = [r[5][name] for r in rows]
    visits = sum(sum(a.costs) for a in arms)
    stable = (
        statistics.fmean(statistics.fmean(x[6]) for x in rows)
        if name == "zero"
        else "-"
    )
    return [
        panel,
        g,
        name,
        n,
        mean(rows, name),
        sum(y <= 1e-9 for a in arms for y in a.regret),
        sum(y > 0.5 for a in arms for y in a.regret),
        max(max(a.regret) for a in arms),
        stable,
        visits,
        visits + 8 * n,
        sum(a.costs.count(0) for a in arms),
        sum(a.costs.count(64) for a in arms),
        *(
            statistics.fmean(getattr(a, k) for a in arms) / 1000
            for k in ("ns", "assign", "rank")
        ),
        n * DRAWS["contracts"],
        *(statistics.fmean(x[i] for x in rows) / 1000 for i in (3, 4)),
    ]


def tables(data, winner):
    costs, pairs, switches = [], [], []
    for p in (*COUNTS, "both"):
        rows = data[p] if p != "both" else data["blind-a"] + data["blind-b"]
        if p in ("dev", "validation"):
            for name in (*NAMES, *MIX):
                costs.append(cost(p, 90, rows, name))
            continue
        groups = {g: [r for r in rows if r[2] == g] for g in (65, 99)}
        for name in (*NAMES, winner, *LEARNED):
            changed = 0
            for a, b in zip(groups[65], groups[99], strict=True):
                short, long = a[5][name], b[5][name]
                require(
                    a[:2] == b[:2] and short.costs == long.costs,
                    "changed budgets or menus",
                )
                changed += sum(
                    x != y for x, y in zip(short.moves, long.moves, strict=True)
                )
            switches.append([p, name, len(rows) * 4, changed])
            for g, items in groups.items():
                costs.append(cost(p, g, items, name))
                if name in LEARNED:
                    for base in (*NAMES, winner):
                        pairs.append([p, g, *compare(items, name, base)])
    return {
        "costs.tsv": prior.render(
            "panel percent method pools regret hits over_half max_regret first_regret visits rows skipped doubled total_us schedule_us rerank_us shared_draws fit_us setup_us",
            costs,
        ),
        "paired.tsv": prior.render(
            "panel percent method control pools reduction lcb adjusted_p wins losses severe affected upper worst panel_id pool slot played alternative nonzero with_extra_loss direction gain_pass risk_pass above_allowance bounded_lcb",
            pairs,
        ),
        "switches.tsv": prior.render("panel method menus changes", switches),
    }


def verdict(text):
    rows = list(csv.DictReader(text.splitlines(), delimiter="\t"))
    require(len(rows) == 36, "missing tests")
    return {
        name: all(
            r["gain_pass"] == r["risk_pass"] == "1"
            if r["panel"] == "both"
            else r["direction"] == "1"
            for r in rows
            if r["method"] == name
        )
        for name in LEARNED
    }


def stable(text):
    fields, *rows = text.splitlines()
    return [
        fields,
        *[
            [
                x
                for k, x in zip(fields.split("\t"), row.split("\t"), strict=True)
                if not k.endswith("_us")
            ]
            for row in rows
        ],
    ]


def audit(directory, seeds, select_only, output, fresh):
    signature = hashlib.sha256()

    def collect(p, weight="-"):
        return list(read(directory / f"{p}.tsv.gz", tasks(seeds, p, weight), signature))

    data = {p: collect(p) for p in ("dev", "validation")}
    winner, choice = select(data["dev"], data["validation"])
    if select_only:
        print(choice, end="")
        return
    require(choice == (HERE / "selected.tsv").read_text(), "changed source selection")
    for panel in ("blind-a", "blind-b"):
        data[panel] = collect(panel, winner)
    results = tables(data, winner)
    results["decisions.sha256"] = signature.hexdigest() + "\n"
    if not fresh:
        checks = []
        for p in COUNTS:
            path = directory / f"{p}.tsv.gz"
            with path.open("rb") as stream:
                checks.append(
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    + f"  {path.name}\n"
                )
        results["records.sha256"] = "".join(checks)
    for k, text in results.items():
        if output:
            require(not fresh, "cannot write reference from replay")
            with (output / k).open("x") as stream:
                stream.write(text)
        else:
            expected = (HERE / k).read_text()
            require(
                stable(text) == stable(expected)
                if fresh and k == "costs.tsv"
                else text == expected,
                f"changed {k}",
            )
    print(
        "Verified all non-clock measurements"
        if fresh
        else "Verified four complete panels including clocks"
    )
    print("Transfer criteria met", verdict(results["paired.tsv"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--write-to", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--jobs", choices=COUNTS)
    mode.add_argument("--records", type=Path)
    mode.add_argument("--fresh", type=Path)
    options = parser.parse_args()
    seeds = json.loads(options.seeds.read_text())
    require(
        registration(seeds) == json.loads((HERE / "registration.json").read_text()),
        "changed registration",
    )
    if options.jobs:
        w = "-"
        if options.jobs.startswith("blind-"):
            rows = csv.DictReader(
                (HERE / "selected.tsv").read_text().splitlines(), delimiter="\t"
            )
            [w] = [r["index"] for r in rows if r["selected"] == "1"]
        for item in tasks(seeds, options.jobs, w):
            print(*item, sep="\t")
    else:
        audit(
            options.records or options.fresh,
            seeds,
            options.select,
            options.write_to,
            bool(options.fresh),
        )
