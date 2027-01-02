# usage: python3 -BS audit.py --records DIR [--summaries NEW_DIR]
"""Independently reconstruct every outcome and test the paired layout contrasts."""

import argparse
import hashlib
import lzma
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from collect_layout import HERE, panels, require
from design import row
from replay import END, Draw, library, match_routes, score

Z = st.NormalDist().inv_cdf(1 - 0.025 / 18)
PRIMARY = ("AE_split", "AE_together", "BE_split", "BE_together")
EXTRA = ("AE_control", "BE_control")
CELLS = PRIMARY + EXTRA


def choose(groups, prior, zone, tape, adaptive):
    seen = []
    evidence = [0.5] * 8
    counts, hits = [0] * 8, [0] * 8
    for cue, payments in tape:
        tail = seen[-4:]
        guard = (1 + sum(tail)) / (2 + len(tail))
        values = []
        for i, g in enumerate(groups):
            n, s = counts[g], hits[g]
            t, u = (s + 1) / (n + 2), (s + 2 * prior[g]) / (n + 2)
            w = evidence[g] if adaptive else 0.25
            rate = t if prior[g] == 0.5 else (1 - w) * t + w * u
            if adaptive:
                rate += 0.25 / math.sqrt(1 + n)
            danger = guard if cue == zone[i] else 1 - guard
            values.append(rate * (4 - 3 * danger))
        a = values.index(max(values))
        yield str(a)
        g = groups[a]
        n, s = counts[g], hits[g]
        hit = payments[a] != -2
        if adaptive:
            t, u = (s + 1) / (n + 2), (s + 2 * prior[g]) / (n + 2)
            if not hit:
                t, u = 1 - t, 1 - u
            left = evidence[g] * u
            evidence[g] = left / (left + (1 - evidence[g]) * t)
        counts[g] += 1
        hits[g] += hit
        if hit:
            seen.append((zone[a] == cue) == (payments[a] == -1))


def cases(seed):
    rng = Draw(seed)
    source, labels = rng.graph()
    target, _ = rng.graph()
    paths = rng.demonstrations(source, 35 if seed % 2 else 90)
    skills = library(source, labels, paths)[0]
    original = rng.probes(source, 0)
    modal = rng.probes(target, 9)
    match = match_routes(original, modal)
    groups = tuple(modal.index(x) for x in modal)
    stats = (
        Counter((groups[match[p % 8]], p >= 8) for p in paths) if match else Counter()
    )
    prior = tuple(
        (1 + stats[g, True]) / (2 + stats[g, True] + stats[g, False]) for g in range(8)
    )
    draws = [(rng(2), rng(100) < 78, rng(100) < 9) for _ in range(384)]
    for rewards in ("AE", "BE"):
        for swap, exchanged in enumerate(((), (2, 3, 6, 7), (2, 3, 4, 5))):
            # Physical gates CD and DE have local routes 2, 3, 6, and 7 before relabeling.
            zone = [i // 4 ^ (route in exchanged) for i, route in enumerate(target)]
            require(
                sum(zone) == 4 and all(zone[i] == zone[i ^ 1] for i in range(8)),
                "zone balance",
            )
            paid = [i for i, p in enumerate(target) if END[p] in rewards]
            split = zone[paid[0]] != zone[paid[1]]
            require(
                len(paid) == 2 and split == (swap == 2 or (rewards == "AE") != swap),
                "layout",
            )
            require(
                (zone[target.index(0)] == zone[target.index(4)]) == (swap == 2),
                "old zones",
            )
            label = rewards + (
                "_control" if swap == 2 else "_split" if split else "_together"
            )
            stages = []
            for cue, protected, slip in draws:
                blocked = cue if protected else 1 - cue
                pay = tuple(
                    -2
                    if END[p ^ slip] not in rewards
                    else -1
                    if zone[i] == blocked
                    else 2
                    for i, p in enumerate(target)
                )
                stages.append((cue, pay))
            prefix = [
                seed,
                rewards,
                swap,
                "".join(map(str, zone)),
                170,
                98,
                skills,
                int(match is not None),
            ]
            yield label, list(map(str, prefix)), groups, prior, zone, stages


def check(raw, case):
    label, prefix, groups, prior, zone, stages = case
    fields = raw.decode("ascii").rstrip("\n").split("\t")
    require(
        raw.endswith(b"\n") and fields[:8] == prefix and len(fields) == 10,
        "setup or zone",
    )
    outcomes = []
    for method, field in zip((True, False), fields[8:], strict=True):
        plans = "".join(
            a
            for start in range(0, 384, 48)
            for a in choose(groups, prior, zone, stages[start : start + 48], method)
        )
        require(field.rsplit(",", 1)[-1] == plans, "decision")
        outcomes.append(score(field, stages, 48))
    return label, outcomes


def upper(k):
    require(0 <= k <= 384, "loss count")
    if k == 384:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        tail = math.fsum(
            math.comb(384, j) * p**j * (1 - p) ** (384 - j) for j in range(k + 1)
        )
        if tail > 0.025 / 12:
            lo = p
        else:
            hi = p
    return hi


def compare(name, ds):
    require(len(ds) == 768, "contrast size")
    sign = -1 if name.endswith("together") else 1
    strata = [ds[j::2] for j in range(2)]
    se = math.sqrt(sum(st.variance(x) for x in strata) / 1536)
    mu = st.fmean(ds)
    low, high = mu - Z * se, mu + Z * se
    a, b = st.fmean(ds[:384]), st.fmean(ds[384:])
    ok = se > 0 and min(sign * a, sign * b, sign * low, sign * high) > 0
    return ok, row(
        name,
        sign,
        mu,
        low,
        high,
        se,
        a,
        b,
        *(st.fmean(x) for x in strata),
        sum(v > 0 for v in ds),
        ds.count(0),
        sum(v < 0 for v in ds),
        min(ds),
        int(ok),
    )


def effects(d):
    x, y, z, w = (d[k] for k in PRIMARY)
    return {**d, "AE_diff": x - y, "BE_diff": z - w, "interaction": (x - y) - (w - z)}


def tables(data):
    ds = defaultdict(list)
    summary = row(
        "cell",
        "partition",
        "evidence",
        "quarter",
        "e_free",
        "q_free",
        "e_delivery",
        "q_delivery",
        "free_delta",
        "delivery_delta",
        "high_severe",
        "low_severe",
        "high_upper",
        "low_upper",
        "severe_tapes",
        "worst_tape",
    )
    for i in range(768):
        values = effects(
            {k: (data[k][i][0].total - data[k][i][1].total) / 384 for k in CELLS}
        )
        for name, value in values.items():
            ds[name].append(value)
    for k in CELLS:
        a, b = zip(*data[k], strict=True)
        severe = [sum(v < -0.25 for v in ds[k][j::2]) for j in range(2)]
        tapes = [
            u - v for x, y in data[k] for u, v in zip(x.tapes, y.tapes, strict=True)
        ]
        total = 768 * 384
        summary += row(
            k,
            "control"
            if k in EXTRA
            else "original"
            if k in ("AE_split", "BE_together")
            else "swapped",
            *(sum(x.total for x in g) / total for g in (a, b)),
            *(sum(x.wins for x in g) / total for g in (a, b)),
            *(1 - sum(x.misses for x in g) / total for g in (a, b)),
            sum(x.wins - y.wins for x, y in data[k]) / total,
            sum(y.misses - x.misses for x, y in data[k]) / total,
            *severe,
            *(upper(n) for n in severe),
            sum(t < -12 for t in tapes),
            min(tapes),
        )
    contrasts = row(
        "contrast",
        "sign",
        "delta",
        "lower",
        "upper",
        "se",
        "a",
        "b",
        "high",
        "low",
        "wins",
        "ties",
        "losses",
        "worst",
        "pass",
    )
    passed = {}
    for name, diffs in ds.items():
        passed[name], result = compare(name, diffs)
        contrasts += result
    layout = all(passed[k] for k in ("interaction", "AE_diff", "BE_diff"))
    reversal = layout and all(passed[k] for k in PRIMARY)
    decisions = row("layout_effect", "reversal", "both_controls") + row(
        int(layout), int(reversal), int(all(passed[k] for k in EXTRA))
    )
    return {
        "summary.tsv": summary,
        "contrasts.tsv": contrasts,
        "decisions.tsv": decisions,
    }


def cost(label, n, decisions):
    require(decisions == n * len(CELLS) * 2 * 384, "live count")
    return row(
        label, n, n * 268, decisions, decisions * 3, decisions * 8, decisions // 2
    )


def audit(records):
    runs = panels()
    missing = [
        f"{s}.tsv.xz" for s, _, _ in runs if not (records / f"{s}.tsv.xz").is_file()
    ]
    require(not missing, "missing layout records " + ", ".join(missing))
    data = defaultdict(list)
    streams = ""
    costs = row(
        "panel",
        "histories",
        "setup",
        "decisions",
        "play",
        "scores",
        "likelihood_updates",
    )
    for label, start, n in runs:
        require(start % 2 == 0 and n == 384, "instructor balance")
        digest = hashlib.sha256()
        decisions = 0
        with lzma.open(records / f"{label}.tsv.xz", "rb") as stream:
            for seed in range(start, start + n):
                for case in cases(seed):
                    raw = stream.readline()
                    digest.update(raw)
                    try:
                        name, trial = check(raw, case)
                    except ValueError as exc:
                        raise ValueError(f"{label} {seed} {case[0]} {exc}") from exc
                    data[name].append(trial)
                    decisions += 384 * len(trial)
            require(not stream.read(1), "extra rows")
        streams += f"{digest.hexdigest()}  {label}.tsv\n"
        costs += cost(label, n, decisions)
    require(
        set(data) == set(CELLS) and all(len(group) == 768 for group in data.values()),
        "cells",
    )
    return {**tables(data), "streams.sha256": streams, "costs.tsv": costs}


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS audit.py --records DIR [--summaries NEW_DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    try:
        results = audit(args.records)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
        for name, value in results.items():
            if args.summaries:
                (args.summaries / name).write_bytes(value.encode())
            else:
                require(
                    (HERE / name).read_bytes() == value.encode(),
                    f"summary mismatch in {name}",
                )
        print("Verified both panels and nine comparisons.")
        print(results["decisions.tsv"], end="")
    except (OSError, ValueError, EOFError, lzma.LZMAError) as error:
        raise SystemExit(f"Layout audit failed. {error}") from error


if __name__ == "__main__":
    main()
