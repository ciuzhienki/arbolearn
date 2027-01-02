# usage: python3 -BS review_initial.py --records DIR [--summaries NEW_DIR]
"""Replay every policy and compare the update with the fixed starting weight."""

import argparse
import hashlib
import lzma
import math
import statistics as st
from collections import defaultdict
from itertools import islice
from pathlib import Path

from gather import HERE, panels, require
from layout import audit as prior
from replay import score

row = prior.row
CELLS = ("AE_split", "AE_together")
PAIRS = ((0, 1, "update"), (1, 2, "weight"), (0, 2, "combined"))


def fixed(groups, initial, zones, tape, w):
    counts = [0] * 8
    hits = [0] * 8
    seen = []
    for cue, rewards in tape:
        recent = seen[-4:]
        p = (1 + sum(recent)) / (2 + len(recent))
        values = []
        for i, g in enumerate(groups):
            n, s = counts[g], hits[g]
            t = (s + 1) / (n + 2)
            u = (s + 2 * initial[g]) / (n + 2)
            chance = t if initial[g] == 0.5 else w * u + (1 - w) * t
            risk = p if cue == zones[i] else 1 - p
            values.append((chance + 0.25 / math.sqrt(1 + n)) * (4 - 3 * risk))
        i = values.index(max(values))
        yield str(i)
        g = groups[i]
        counts[g] += 1
        if rewards[i] != -2:
            hits[g] += 1
            seen.append((zones[i] == cue) == (rewards[i] == -1))


def check(raw, case):
    _, prefix, groups, initial, zones, stages = case
    fields = raw.decode("ascii").rstrip("\n").split("\t")
    require(
        raw.endswith(b"\n") and len(fields) == 11 and fields[:8] == prefix,
        "history or setup",
    )
    paths = []
    results = []
    for field, weight in zip(fields[8:], (None, 0.5, 0.25), strict=True):
        path = ""
        for i in range(0, 384, 48):
            inputs = groups, initial, zones, stages[i : i + 48]
            policy = (
                prior.choose(*inputs, True)
                if weight is None
                else fixed(*inputs, weight)
            )
            path += "".join(policy)
        require(field.rsplit(",", 1)[-1] == path, "policy")
        paths.append(path)
        results.append(score(field, stages, 48))
    e, h = paths[:2]
    require(e[::48] == h[::48], "initial policy")
    changes = [a != b for a, b in zip(e, h, strict=True)]
    games = sum(any(changes[j : j + 48]) for j in range(0, 384, 48))
    return results, games, sum(changes)


def estimate(cell, name, raw):
    require(len(raw) == 768, "history count")
    d = [x / 384 for x in raw]
    a, b = st.fmean(d[:384]), st.fmean(d[384:])
    mu = st.fmean(d)
    se = math.sqrt((st.variance(d[::2]) + st.variance(d[1::2])) / 1536)
    lo, hi = mu - prior.Z * se, mu + prior.Z * se
    direction = 0
    if se > 0:
        direction = int(min(a, b, lo) > 0) - int(max(a, b, hi) < 0)
    slack = (4 if cell in CELLS else 8) * math.sqrt(2 * math.log(18 / 0.025) / 768)
    return direction, row(
        cell,
        name,
        mu,
        lo,
        hi,
        se,
        a,
        b,
        st.fmean(d[::2]),
        st.fmean(d[1::2]),
        sum(x > 0 for x in raw),
        raw.count(0),
        sum(x < 0 for x in raw),
        min(d),
        direction,
        mu - slack,
        mu + slack,
    )


def tables(data):
    summary = row(
        "cell",
        "evidence",
        "half",
        "quarter",
        "same_first",
        "changed_games",
        "changed_stages",
    )
    risks = row(
        "cell",
        "contrast",
        "high_severe",
        "low_severe",
        "high_upper",
        "low_upper",
        "severe_games",
        "worst_game",
        "reverse_high",
        "reverse_low",
        "reverse_games",
        "reverse_worst",
    )
    means = row(
        "cell",
        "contrast",
        "mean",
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
        "direction",
        "bounded_lower",
        "bounded_upper",
    )
    values = {}
    safe = True
    for cell in CELLS:
        trials, games, actions = zip(*data[cell], strict=True)
        require(len(trials) == 768, "cell size")
        summary += row(
            cell,
            *(st.fmean(x[i].total for x in trials) / 384 for i in range(3)),
            len(trials) * 8,
            sum(games),
            sum(actions),
        )
        for i, j, name in PAIRS:
            d = [x[i].total - x[j].total for x in trials]
            values[cell, name] = d
            counts = [sum(t < -96 for t in d[k::2]) for k in (0, 1)]
            upper = [prior.upper(n) for n in counts]
            if name == "update":
                safe &= max(upper) < 0.05
            tapes = [
                a - b
                for x in trials
                for a, b in zip(x[i].tapes, x[j].tapes, strict=True)
            ]
            risks += row(
                cell,
                name,
                *counts,
                *upper,
                sum(t < -12 for t in tapes),
                min(tapes),
                *(sum(t > 96 for t in d[k::2]) for k in (0, 1)),
                sum(t > 12 for t in tapes),
                -max(tapes),
            )
        triples = zip(*(values[cell, name] for _, _, name in PAIRS), strict=True)
        require(all(a + b == c for a, b, c in triples), "weight decomposition")
    for _, _, name in PAIRS:
        values["difference", name] = [
            x - y for x, y in zip(*(values[c, name] for c in CELLS), strict=True)
        ]
    signs = {}
    for key, d in values.items():
        signs[key], line = estimate(*key, d)
        means += line
    gain = all(signs[c, "update"] == 1 for c in CELLS)
    return {
        "summary.tsv": summary,
        "contrasts.tsv": means,
        "risks.tsv": risks,
        "decisions.tsv": row("gain", "risk_below_limit") + row(int(gain), int(safe)),
    }


def audit(records):
    runs = panels()
    missing = [s for s, _, _ in runs if not (records / f"{s}.tsv.xz").is_file()]
    require(not missing, "missing panels " + ", ".join(missing))
    data = defaultdict(list)
    costs = row(
        "panel",
        "histories",
        "setup",
        "decisions",
        "live",
        "scores",
        "likelihood_updates",
    )
    streams = ""
    for panel, first, n in runs:
        digest = hashlib.sha256()
        decisions = 0
        require(first % 2 == 0 and n == 384, "panel")
        with lzma.open(records / f"{panel}.tsv.xz", "rb") as stream:
            for seed in range(first, first + n):
                for cell, case in zip(CELLS, islice(prior.cases(seed), 2), strict=True):
                    raw = stream.readline()
                    digest.update(raw)
                    require(cell == case[0], "assignment")
                    data[cell].append(check(raw, case))
                    decisions += 3 * 384
            require(not stream.read(1), "extra records")
        costs += row(
            panel, n, n * 268, decisions, 3 * decisions, 8 * decisions, decisions // 3
        )
        streams += f"{digest.hexdigest()}  {panel}.tsv\n"
    return {**tables(data), "costs.tsv": costs, "streams.sha256": streams}


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS review_initial.py --records DIR [--summaries NEW_DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    try:
        output = audit(args.records)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
        for name, text in output.items():
            if args.summaries:
                (args.summaries / name).write_bytes(text.encode())
            else:
                require(
                    (HERE / name).read_bytes() == text.encode(), f"mismatch in {name}"
                )
        print("Verified all three policies and nine contrasts")
        print(output["decisions.tsv"], end="")
    except (ValueError, OSError, EOFError, lzma.LZMAError) as exc:
        raise SystemExit(f"Update audit failed. {exc}") from exc


if __name__ == "__main__":
    main()
