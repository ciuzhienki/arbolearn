# usage: review.py (--records DIR | --fresh FILE | --jobs)
"""Verify contracts, every assignment, the three registered gates, and batch costs."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "benefit"
sys.path[:0] = [str(HERE.parent), str(PRIOR)]

import plan
import run
from dispatch import maximize, quantize
from evidence import upper
from fit import features, parse, sequential
from measure import render
from oracle import Root, Stream, roots
from plan import DRAWS, ROOT, digest, require, sources
from readings import top

NAMES = (
    "floor",
    "original",
    "shift-floor",
    "shift-original",
    "anchor",
    "tuned",
    "half",
    "zero",
)
PANELS = ("blind-a", "blind-b")
ALPHA = 0.05 / 3
PROTECTED = sorted(
    (x for x in itertools.product((1, 2, 4), repeat=8) if sum(x) == 16),
    key=lambda x: (x.count(4), x),
)


def registration(seeds):
    require(tuple(sorted(seeds)) == PANELS and len(set(seeds.values())) == 2, "salts")
    for salt in seeds.values():
        require(len(salt) == 64 and bytes.fromhex(salt).hex() == salt, "invalid salt")
    envs = ROOT / "crates" / "envs"
    return {
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "seed_sha256": {k: digest(s.encode()) for k, s in seeds.items()},
        "sources": sources(
            [
                ROOT / "Cargo.toml",
                ROOT / "Cargo.lock",
                envs / "Cargo.toml",
                *(ROOT / "src").rglob("*.rs"),
                *(envs / "src").rglob("*.rs"),
                HERE.parent / "src/tasks.rs",
                PRIOR / "anchors.tsv",
                PRIOR / "coefficients.tsv",
                *(
                    HERE / f
                    for f in ("main.rs", "review.py", "build.py", "test_floor.py")
                ),
                *(
                    d / f"{name}.py"
                    for d, modules in [
                        (HERE.parent, "plan measure oracle inference audit"),
                        (PRIOR, "readings run fit evidence dispatch"),
                    ]
                    for name in modules.split()
                ),
            ]
        ),
    }


def jobs(seeds):
    known = set()
    for module in (plan, run):
        previous = json.loads((module.HERE / "seeds.json").read_text())
        known.update(s for p in previous for _, _, s in module.jobs(previous, p))
    tasks = []
    for p in PANELS:
        for i in range(4096):
            seed = int(digest(f"floor:{seeds[p]}:{i}".encode())[:16], 16)
            require(seed not in known, "overlapping seed")
            known.add(seed)
            tasks.append((p, i, seed))
    return tasks


def protect(scores):
    """Exhaustively rank all feasible plans, independently of the Rust dynamic program."""
    # Put the repeated slot at 4 to allow direct indexing by the number of half budgets.
    values = [(*row, row[-1]) for row in scores]
    best = max(
        PROTECTED,
        key=lambda plan: sum(row[x] for row, x in zip(values, plan, strict=True)),
    )
    donors = [i for i, x in enumerate(best) if x == 1]
    for i, level in enumerate(best):
        if level == 4:
            gain = values[i][4] - values[i][2]
            for a, b in itertools.combinations(donors, 2):
                require(
                    gain > sum(values[j][2] - values[j][1] for j in (a, b)),
                    "nonpositive transfer",
                )
    return best


def verify_root(line, data, weights):
    state, seed, truth = data
    marker, key, first, second, logged = line
    require((marker, int(key)) == ("R", seed), "root seed")
    q, r = (tuple(map(float, x.split(","))) for x in (first, second))
    require(len(q) == len(r) == 32 and all(0 <= v <= 9 for v in q + r), "prediction")
    root = Root(state, truth, q, r)
    x = (1.0, *features(root))
    scores = (0, *map(int, logged.split(",")))
    require(len(scores) == 4, "gain count")
    for i, score in enumerate(scores[1:]):
        raw = sequential(
            a * b for a, b in zip(x, weights[7 * i : 7 * i + 7], strict=True)
        )
        # The last bit of exp/log can differ across CPUs. Always use the logged integers for optimization and the strict test.
        require(
            score == quantize(raw) or abs(score - raw * 1e9) <= 0.50001,
            "predicted gain",
        )
    return scores, root, top(root, seed)[0]


def verify_fits(seed, inputs):
    """Reconstruct the two critic sample streams on the first pool of each panel."""
    rng = Stream(seed)
    for root in inputs:
        rates = [rng.uniform() for _ in range(32)]
        fit = Stream(rng.next())
        rng.next()
        for scores in (None, root.q, root.r):
            for i, rate in enumerate(rates):
                expect = 9 * sum(fit.uniform() < rate for _ in range(16)) / 16
                if scores is not None:
                    require(abs(expect - scores[i]) < 1e-10, "critic samples")


def read_pool(lines, panel, i, seed, weights):
    marker, p, idx, key, ns, draws = next(lines)
    require((marker, p, int(idx), int(key)) == ("P", panel, i, seed), "pool order")
    require(int(ns) > 0 and int(draws) == DRAWS["contracts"], "fit cost")
    scores, inputs, picks = zip(
        *(verify_root(next(lines), data, weights) for data in roots("contracts", seed)),
        strict=True,
    )
    if i == 0:
        verify_fits(seed, inputs)
    locked = protect(scores)
    original = maximize(scores)[16][1]
    plans = [
        locked,
        original,
        locked[1:] + locked[:1],
        original[1:] + original[:1],
        *((n,) * 8 for n in (2, 2, 1, 0)),
    ]
    batches = {}
    matched = {}
    for offset in range(8):
        pos = (i + (-offset if i // 8 % 2 else offset)) % 8
        marker, name, elapsed, *rows = next(lines)
        require((marker, name) == ("D", NAMES[pos]) and int(elapsed) > 0, "batch order")
        actions = []
        costs = plans[pos]
        width = 8 if name == "tuned" else 2
        for j, (item, units, root) in enumerate(zip(rows, costs, inputs, strict=True)):
            action, visits, initial, recurrent = map(int, item.split(","))
            require(visits == recurrent == 16 * units and initial == 1, "budget")
            require(
                action in root.mean[:width] if units else action == picks[j], "action"
            )
            key = j, units, width
            require(matched.setdefault(key, action) == action, "unmatched decisions")
            actions.append(action)
        regret = tuple(
            x.best - x.truth[a] for x, a in zip(inputs, actions, strict=True)
        )
        batches[name] = (regret, tuple(actions), costs, int(elapsed) / 1000)
    return panel, i, int(ns) / 1000, batches


def interval(samples, alpha=0.05):
    avg = statistics.fmean(samples)
    se = statistics.stdev(samples) / math.sqrt(len(samples))
    radius = statistics.NormalDist().inv_cdf(1 - alpha / 2) * se
    p = math.erfc(abs(avg) / se / math.sqrt(2)) if se else 1.0
    return avg, avg - radius, avg + radius, p


def discordance(a, b):
    worse = sum(x and not y for x, y in zip(a, b, strict=True))
    better = sum(y and not x for x, y in zip(a, b, strict=True))
    n = better + worse
    return worse, better, sum(math.comb(n, i) for i in range(worse + 1)) / (1 << n)


def contrast(pools, name, base):
    means, risks, times = [], [], []
    wins = losses = severe = 0
    worst = (0, "-", -1, -1, -1, -1)
    for panel, i, _, batches in pools:
        q, actions, _, t = batches[name]
        ref, choices, _, other = batches[base]
        differences = [x - y for x, y in zip(q, ref, strict=True)]
        means.append(statistics.fmean(differences))
        risks.append(max(differences) > 0.5)
        times.append(t - other)
        for j, d in enumerate(differences):
            wins += d < -1e-9
            losses += d > 1e-9
            severe += d > 0.5
            if d > worst[0]:
                worst = d, panel, i, j, actions[j], choices[j]
    blocks = [statistics.fmean(times[j : j + 16]) for j in range(0, len(times), 16)]
    row = [*interval(means)[:3], wins, losses, severe, sum(risks), *worst]
    clock = [*interval(blocks)[:3], sum(t < 0 for t in times)]
    return row, clock, means, risks


def tables(pools):
    pairs, clocks, tests = [], [], []
    for p in (*PANELS, "both"):
        subset = [x for x in pools if p == "both" or x[0] == p]
        n = len(subset)
        for name in NAMES:
            batches = [x[3][name] for x in subset]
            times = [x[3] for x in batches]
            counts = Counter(level for batch in batches for level in batch[2])
            visits = sum(level * k * 16 for level, k in counts.items())
            require(
                visits == n * {"zero": 0, "half": 128}.get(name, 256), "total visits"
            )
            info = [
                p,
                name,
                n,
                statistics.fmean(statistics.fmean(x[0]) for x in batches),
                visits,
                visits + n * 8,
            ]
            clocks.append(
                [
                    *info,
                    *(counts[k] for k in (0, 1, 2, 4)),
                    statistics.fmean(times),
                    statistics.median(times),
                    n * DRAWS["contracts"],
                    statistics.fmean(x[2] for x in subset),
                ]
            )
        anchors = {}
        for name, base in [*(("floor", x) for x in NAMES[1:]), ("original", "anchor")]:
            row, clock, changes, risks = contrast(subset, name, base)
            pairs.append([p, name, base, n, *row, *clock])
            if base == "anchor":
                anchors[name] = changes, risks
        changes, events = anchors["floor"]
        previous = anchors["original"][1]
        worse, better, p_drop = discordance(events, previous)
        mean, lo, hi, p_mean = interval(changes, ALPHA)
        limit = upper(sum(events), n, ALPHA)
        direction = mean < 0 and sum(events) / n < 0.05 and worse < better
        tests.append(
            [
                p,
                n,
                mean,
                lo,
                hi,
                min(1, 3 * p_mean),
                sum(events),
                limit,
                sum(previous),
                worse,
                better,
                min(1, 3 * p_drop),
                int(direction),
            ]
        )
    return {
        "tests.tsv": render(
            "panel pools delta lo hi adj_p severe upper previous new removed adj_drop_p direction",
            tests,
        ),
        "costs.tsv": render(
            "panel name pools regret visits rows zero half full double mean_us median_us shared_draws shared_fit_us",
            clocks,
        ),
        "paired.tsv": render(
            "panel name base pools delta lo hi wins losses severe_roots severe_pools worst panel_id pool root action other delta_us lo_us hi_us faster",
            pairs,
        ),
    }


def analyze(path, tasks):
    require(path.is_file(), f"missing records at {path}")
    weights = parse((PRIOR / "coefficients.tsv").read_text())["contracts", 32]
    with gzip.open(path, "rt") as src:
        lines = csv.reader(src, delimiter="\t")
        pools = [read_pool(lines, *task, weights) for task in tasks]
        require(next(lines, None) is None, "extra records")
    return tables(pools)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--write-to", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--records", type=Path)
    modes.add_argument("--fresh", type=Path)
    modes.add_argument("--jobs", action="store_true")
    args = parser.parse_args()
    seeds = json.loads(args.seeds.read_text())
    require(
        registration(seeds) == json.loads((HERE / "registration.json").read_text()),
        "changed registration",
    )
    tasks = jobs(seeds)
    if args.jobs:
        for job in tasks:
            print(*job, sep="\t")
        return
    path = args.fresh or args.records / "panels.tsv.gz"
    require(path.is_file(), f"missing records at {path}")
    if args.records:
        with path.open("rb") as src:
            checksum = (
                hashlib.file_digest(src, "sha256").hexdigest() + f"  {path.name}\n"
            )
        if not args.write_to:
            require(
                checksum == (HERE / "records.sha256").read_text(),
                "archive digest mismatch",
            )
    results = analyze(path, tasks)
    if args.records:
        results["records.sha256"] = checksum
    for name, text in results.items():
        if args.write_to:
            require(args.records, "only original records can produce summaries")
            (args.write_to / name).write_text(text)
            continue
        expected = (HERE / name).read_text()
        if args.fresh and name != "tests.tsv":
            stop = {"costs.tsv": 10, "paired.tsv": 18}[name]

            def stable(table, count=stop):
                return [line.split("\t")[:count] for line in table.splitlines()]

            require(stable(text) == stable(expected), f"changed results in {name}")
        else:
            require(text == expected, f"changed {name}")
    print(
        "Verified all non-clock summaries"
        if args.fresh
        else "Verified both complete contract panels"
    )


if __name__ == "__main__":
    main()
