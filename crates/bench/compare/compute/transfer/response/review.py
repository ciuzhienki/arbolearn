# usage: python3 -BS review.py --records DIR [--summaries NEW_DIR]
"""Evaluate announced and concealed policies without fitting new reporter models."""

import argparse
import hashlib
import lzma
import math
import statistics as st
import struct
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "continuation"))
from analysis import row
from scoring import ROOT, SCHEDULES, Draw, observations

from game import (
    HERE,
    METHODS,
    OPPONENTS,
    Past,
    records,
    require,
    response,
    score,
    tables,
)

BUDGETS = (8, 16)
LAWS = ("sudden", "noisy")
POLICIES = (
    *((m, "mixed") for m in METHODS[1:6]),
    *((m, "coin") for m in METHODS[:6]),
    ("greedy", "mean"),
)
CHANGES = (
    ("forecast", "original"),
    ("reverse", "forecast"),
    ("fitted", "reverse"),
    ("worst", "oracle_reverse"),
)
EPS = 1e-12
ERROR = 0.025 / 768
Z = st.NormalDist().inv_cdf(1 - ERROR)


def verify():
    files = set()
    for line in (HERE / "source.sha256").read_text().splitlines():
        h, name = line.split("  ", 1)
        path = ROOT / name
        require(
            path.is_file()
            and not path.is_symlink()
            and name not in files
            and hashlib.sha256(path.read_bytes()).hexdigest() == h,
            f"changed input {name}",
        )
        files.add(name)
    require(
        all(
            str((HERE / name).relative_to(ROOT)) in files
            for name in ("review.py", "test_review.py", "protocol.md", "game.py")
        ),
        "incomplete source inventory",
    )


def stream(source, seed, law, data):
    past = Past()
    rng = Draw(seed)
    cue = 65 if law == "noisy" else 75
    q = 75 if seed % 2 == 0 else 25
    for t, p in enumerate(SCHEDULES[law]):
        line = source.readline()
        fields = line.removesuffix("\n").split("\t")
        require(
            line.endswith("\n")
            and len(fields) == 99
            and fields[:3] == [str(seed), law, str(t)],
            "ordered batch",
        )
        before = past.forecast()
        for j, n in enumerate(BUDGETS):
            for name, (votes, baseline) in tables(fields, j, past).items():
                policy = response(votes, before)
                returns = score(policy, p, q, cue)
                require(abs(returns[0] - baseline) < 1e-12, "original score")
                if name in ("coin", "fresh"):
                    require(all(v == baseline for v in returns), "private coin payoff")
                for opponent, v in zip(OPPONENTS, returns, strict=True):
                    data[law, n, opponent, name].append(v)
        log = tuple(observations(rng, p, q, cue))
        require(
            bytes((x << 4) | (c << 1) | (x == g) for x, c, g in log).hex() == fields[6],
            "recorded games",
        )
        if t < 7:
            for x, c, g in log:
                past.observe(g, g == x, c)


@lru_cache(maxsize=385)
def upper(count):
    require(0 <= count <= 384, "event count")
    if count == 384:
        return 1.0
    lo, hi = 0.0, 1.0
    weights = [math.comb(384, i) for i in range(count + 1)]
    for _ in range(55):
        p = (lo + hi) / 2
        tail = math.fsum(
            w * (p**i) * ((1 - p) ** (384 - i)) for i, w in enumerate(weights)
        )
        if tail > ERROR:
            lo = p
        else:
            hi = p
    return hi


def pair(key, left, right):
    require(len(left) == len(right) == 6144, "expected 768 streams")
    changes = [x - y for x, y in zip(left, right, strict=True)]
    streams = [changes[i : i + 8] for i in range(0, 6144, 8)]
    delta = [st.fmean(s) for s in streams]
    mean = st.fmean(delta)
    groups = (delta[::2], delta[1::2])
    se = math.sqrt(sum(st.variance(g) for g in groups) / 1536)
    wins = sum(x > EPS for x in delta)
    losses = sum(x < -EPS for x in delta)
    interval = row(
        *key,
        mean,
        mean - Z * se,
        mean + Z * se,
        se,
        st.fmean(delta[:384]),
        st.fmean(delta[384:]),
        *(st.fmean(g) for g in groups),
        wins,
        768 - wins - losses,
        losses,
        min(delta),
        min(changes),
        st.fmean(changes[::8]),
        st.fmean(x for s in streams for x in s[1:]),
    )
    counts = [sum(min(s) < -1 / 32 - EPS for s in streams[j::2]) for j in (0, 1)]
    tail = row(*key, *counts, *map(upper, counts))
    return mean, interval, tail


def crossing(original, other):
    if abs(original) <= EPS:
        return "all" if abs(other) <= EPS else 0.0
    if abs(other) <= EPS:
        return 1.0
    if original * other < 0:
        return original / (original - other)
    return "none"


def reports(data):
    keys = ("schedule", "visits", "fixed", "first", "second")
    header = row(
        *keys,
        "delta",
        "lower",
        "upper",
        "se",
        "a",
        "b",
        "bias75",
        "bias25",
        "wins",
        "ties",
        "losses",
        "worst_stream",
        "worst_batch",
        "first_batch",
        "later",
    )
    policy = header
    opponent = header
    risks = row("axis", *keys, "severe75", "severe25", "upper75", "upper25")
    summary = row("schedule", "visits", "reporter", *OPPONENTS)
    crossings = row(
        "schedule",
        "visits",
        "first",
        "second",
        "original",
        "fitted",
        "worst",
        "fitted_fraction",
        "worst_fraction",
    )
    total = 0
    for law in LAWS:
        for n in BUDGETS:
            for m in METHODS:
                summary += row(
                    law, n, m, *(st.fmean(data[law, n, o, m]) for o in OPPONENTS)
                )
                if m in METHODS[:6]:
                    for a, b in CHANGES:
                        _, line, event = pair(
                            (law, n, m, a, b), data[law, n, a, m], data[law, n, b, m]
                        )
                        opponent += line
                        risks += "opponent\t" + event
                        total += 1
            for m, r in POLICIES:
                margins = {}
                for o in OPPONENTS:
                    d, line, event = pair(
                        (law, n, o, m, r), data[law, n, o, m], data[law, n, o, r]
                    )
                    margins[o] = d
                    policy += line
                    risks += "reporter\t" + event
                    total += 1
                f, a, b = (margins[o] for o in ("original", "fitted", "worst"))
                crossings += row(law, n, m, r, f, a, b, crossing(f, a), crossing(f, b))
    require(total == 384 and len(data) == 192, "comparison matrix")
    return {
        "summary.tsv": summary,
        "contrasts.tsv": policy,
        "opponents.tsv": opponent,
        "risks.tsv": risks,
        "crossings.tsv": crossings,
    }


def evaluate(folder):
    verify()
    data = defaultdict(list)
    costs = row(
        "panel",
        "seeds",
        "streams",
        "batches",
        "completed_games_used",
        "policy_evaluations",
        "public_prefixes",
        "scores",
        "new_trials",
        "new_games",
    )
    for tag, start, n in records(folder):
        with lzma.open(
            folder / f"{tag}.tsv.xz", "rt", encoding="ascii", newline=""
        ) as source:
            for seed in range(start, start + n):
                for law in LAWS:
                    stream(source, seed, law, data)
            require(not source.read(1), "extra rows")
        streams = n * len(LAWS)
        calls = streams * 8 * len(BUDGETS) * len(METHODS)
        costs += row(
            tag,
            n,
            streams,
            streams * 8,
            streams * 56,
            calls,
            15 * calls,
            len(OPPONENTS) * calls,
            0,
            0,
        )
    return {**reports(data), "costs.tsv": costs}


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS review.py --records DIR [--summaries NEW_DIR]"
    )
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(args.records)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
        for name, text in result.items():
            if args.summaries:
                (args.summaries / name).write_bytes(text.encode())
            else:
                require((HERE / name).read_bytes() == text.encode(), f"changed {name}")
        print("Recomputed the six opponents, 384 paired means, and 768 event bounds")
    except (OSError, EOFError, ValueError, lzma.LZMAError, struct.error) as error:
        raise SystemExit(f"Response review failed. {error}") from error


if __name__ == "__main__":
    main()
