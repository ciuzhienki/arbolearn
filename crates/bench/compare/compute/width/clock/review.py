# usage: review.py (--jobs | --records DIR | --fresh FILE) [--seeds FILE] [--write-to DIR]
"""Compare the six registered bounds and all archived or replayed decisions."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from decision import HERE, METHODS, prior, read
from plan import DRAWS, digest, require, sources

PANELS = prior.PANELS
ALPHA = 0.05 / 6
Z = statistics.NormalDist().inv_cdf(1 - ALPHA)
TIMING = {
    "costs.tsv": {"mean_us", "median_us", "fit_us"},
    "paired.tsv": {"faster"},
    "tests.tsv": {
        "gap_us",
        "lcb_us",
        "adj_time_p",
        "lag0_us",
        "lag16_us",
        "time_direction",
        "time_pass",
    },
}


def registration(seeds):
    require(set(seeds) == set(PANELS) and len(set(seeds.values())) == 2, "panels")
    for salt in seeds.values():
        require(len(salt) == 64 and bytes.fromhex(salt).hex() == salt, "invalid salt")
    before = json.loads((prior.HERE / "registration.json").read_text())
    require(
        before
        == prior.registration(json.loads((prior.HERE / "seeds.json").read_text())),
        "changed original study",
    )
    return {
        "reviewed_draft_sha256": "8590932243fc2c31c28e0da6a0cf24537d54f2b70869898c05c9fd46c873ab45",
        "measured_worker_sha256": "7d262c42e13490b1f3302efc96264339b2034bb1b97cb981876d7853821a17dd",
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "seed_sha256": {p: digest(k.encode()) for p, k in seeds.items()},
        "sources": sources(
            [
                prior.HERE / "registration.json",
                *(x.HERE / "seeds.json" for x in (prior, prior.plan, prior.run)),
                *(
                    HERE / f
                    for f in (
                        "main.rs",
                        "build.py",
                        "decision.py",
                        "review.py",
                        "test_clock.py",
                    )
                ),
            ]
        ),
    }


def jobs(seeds):
    known = set(range(10000, 10064))
    for source in (prior, prior.plan, prior.run):
        prev = json.loads((source.HERE / "seeds.json").read_text())
        group = (
            prior.jobs(prev)
            if source is prior
            else [item for p in prev for item in source.jobs(prev, p)]
        )
        known.update(x[2] for x in group)
    tasks = []
    for p in PANELS:
        for i in range(8192):
            seed = int(digest(f"clock:{seeds[p]}:{i}".encode())[:16], 16)
            require(seed not in known, "overlapping seed")
            known.add(seed)
            tasks.append((p, i, seed))
    return tasks


def variance(blocks, lag):
    """Weighted lagged cross-products without crossing a panel boundary."""
    m = len(blocks)
    mean = statistics.fmean(blocks)
    e = [x - mean for x in blocks]
    require(m > 1 and lag >= 0, "insufficient timing blocks")
    total = math.fsum(x * x for x in e)
    for h in range(1, min(lag + 1, m)):
        total += (
            2
            * (1 - h / (lag + 1))
            * math.fsum(x * y for x, y in zip(e[h:], e[:-h], strict=True))
        )
    return total * m / (m - 1)


def bound(avg, var):
    if var <= 0:
        return -math.inf, 1.0
    se = math.sqrt(var)
    return avg - Z * se, min(1.0, 3 * math.erfc(avg / (math.sqrt(2) * se)))


def timing(parts, lag):
    total = sum(map(len, parts))
    avg = math.fsum(math.fsum(chunk) for chunk in parts) / total
    var = math.fsum(variance(chunk, lag) for chunk in parts) / total**2
    return avg, *bound(avg, var)


def compare(panel, pools, fixed):
    benefits, risks, times = [], [], {}
    wins = losses = severe = large = faster = 0
    worst = (0, "-", -1, -1, -1, -1)
    for p, i, _, data in pools:
        moves, loss, us = data[0]
        ref, baseline, other = data[fixed]
        delta = [x - y for x, y in zip(baseline, loss, strict=True)]
        benefits.append(statistics.fmean(delta))
        risks.append(min(delta) < -0.5)
        large += max(delta) > 0.5
        faster += us < other
        times.setdefault(p, []).append((other - us) if fixed == 38 else (us - other))
        for j, d in enumerate(delta):
            wins += d > 1e-9
            losses += d < -1e-9
            severe += d < -0.5
            if -d > worst[0]:
                worst = (-d, p, i, j, moves[j], ref[j])
    n = len(pools)
    keys = [panel, fixed, n]
    mean = statistics.fmean(benefits)
    se2 = statistics.variance(benefits) / n
    paired = [
        *keys,
        mean,
        mean - 1.96 * math.sqrt(se2),
        mean + 1.96 * math.sqrt(se2),
        wins,
        losses,
        severe,
        sum(risks),
        large,
        *worst,
        faster,
    ]
    if fixed == 32:
        return paired, None
    require(all(len(t) % 16 == 0 for t in times.values()), "partial timing block")
    blocks = [
        [statistics.fmean(t[j : j + 16]) for j in range(0, len(t), 16)]
        for t in times.values()
    ]
    lower, pval = bound(mean, se2)
    upper = prior.upper(sum(risks), n, ALPHA)
    gap, time_lower, p_time = timing(blocks, 4)
    tests = [
        *keys,
        mean,
        lower,
        pval,
        sum(risks),
        upper,
        gap,
        time_lower,
        p_time,
        timing(blocks, 0)[1],
        timing(blocks, 16)[1],
        int(mean > 0 and sum(risks) / n < 0.05),
        int(gap > 0),
        int(lower > 0),
        int(upper < 0.05),
        int(time_lower > 0),
    ]
    return paired, tests


def tables(pools):
    clocks, pairs, tests = [], [], []
    for panel in (*PANELS, "both"):
        sample = [x for x in pools if panel == "both" or x[0] == panel]
        n = len(sample)
        for fixed in METHODS:
            times = [x[3][fixed][2] for x in sample]
            regret = statistics.fmean(statistics.fmean(x[3][fixed][1]) for x in sample)
            visits = n * 8 * (fixed or 32)
            clocks.append(
                [
                    panel,
                    fixed or "protected",
                    n,
                    regret,
                    visits,
                    visits + 8 * n,
                    statistics.fmean(times),
                    statistics.median(times),
                    n * DRAWS["contracts"],
                    statistics.fmean(x[2] for x in sample),
                ]
            )
            if fixed:
                pair, test = compare(panel, sample, fixed)
                pairs.append(pair)
                if test:
                    tests.append(test)
    return {
        "costs.tsv": prior.render(
            "panel method pools regret visits rows mean_us median_us shared_draws fit_us",
            clocks,
        ),
        "paired.tsv": prior.render(
            "panel fixed pools reduction lo hi wins losses severe severe_pools gain_pools worst panel_id pool menu protected reference faster",
            pairs,
        ),
        "tests.tsv": prior.render(
            "panel fixed pools reduction lcb adj_gain_p severe_pools upper gap_us lcb_us adj_time_p lag0_us lag16_us quality_direction time_direction gain_pass risk_pass time_pass",
            tests,
        ),
    }


def verdict(text):
    rows = list(csv.DictReader(text.splitlines(), delimiter="\t"))
    require(
        [(r["panel"], r["fixed"]) for r in rows]
        == [(p, n) for p in (*PANELS, "both") for n in ("36", "38")],
        "test rows",
    )
    passed = True
    unstable = False
    for row in rows:
        if row["panel"] == "both":
            passed &= all(
                row[name] == "1" for name in ("gain_pass", "risk_pass", "time_pass")
            )
            unstable |= (float(row["lag16_us"]) > 0) != (row["time_pass"] == "1")
        else:
            passed &= row["quality_direction"] == row["time_direction"] == "1"
    return passed, unstable


def stable(name, text):
    if name not in TIMING:
        return text
    header, *rows = text.splitlines()
    fields = header.split("\t")
    labels = TIMING[name]
    require(len(set(fields)) == len(fields) and labels <= set(fields), "bad header")
    return (
        header,
        [
            [
                x
                for key, x in zip(fields, row.split("\t"), strict=True)
                if key not in labels
            ]
            for row in rows
        ],
    )


def analyze(path, tasks, fresh, output):
    require(path.is_file(), f"missing clock records at {path}")
    results = {}
    if not fresh:
        with path.open("rb") as src:
            checksum = (
                hashlib.file_digest(src, "sha256").hexdigest() + f"  {path.name}\n"
            )
        if not output:
            require(
                checksum == (HERE / "records.sha256").read_text(), "changed archive"
            )
        results["records.sha256"] = checksum
    signature = hashlib.sha256()
    pools = list(read(path, tasks, signature))
    results["decisions.sha256"] = signature.hexdigest() + "\n"
    results.update(tables(pools))
    for name, text in results.items():
        if output:
            require(not fresh, "fresh runs cannot rewrite reference summaries")
            with (output / name).open("x") as stream:
                stream.write(text)
        else:
            original = (HERE / name).read_text()
            require(
                stable(name, text) == stable(name, original)
                if fresh
                else text == original,
                f"changed {name}",
            )
    if not fresh:
        passed, unstable = verdict(results["tests.tsv"])
        print("Joint criteria met", passed, "| Timing unstable at lag 16", unstable)
    print(
        "Verified every action and all fixed work"
        if fresh
        else "Verified both panels including elapsed time"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--write-to", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--jobs", action="store_true")
    mode.add_argument("--fresh", type=Path)
    mode.add_argument("--records", type=Path)
    args = parser.parse_args()
    seeds = json.loads(args.seeds.read_text())
    require(
        registration(seeds) == json.loads((HERE / "registration.json").read_text()),
        "changed registration",
    )
    tasks = jobs(seeds)
    if args.jobs:
        for task in tasks:
            print(*task, sep="\t")
    else:
        analyze(
            args.fresh or args.records / "panels.tsv.gz",
            tasks,
            bool(args.fresh),
            args.write_to,
        )
