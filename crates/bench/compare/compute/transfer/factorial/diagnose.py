# usage: python3 -BS diagnose.py --base DIR --records DIR [--summaries NEW_DIR]
"""Pair the saved layout decisions with independent replay of the two missing paths."""

import argparse
import hashlib
import lzma
import math
import statistics as st
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from capture import HERE, original, panels, require
from layout import audit as prior
from replay import score

row = prior.row
PAIRS = {
    "rule0": ("e0", "q0"),
    "rule25": ("e25", "q25"),
    "bonus_e": ("e25", "e0"),
    "bonus_q": ("q25", "q0"),
}
Z = st.NormalDist().inv_cdf(1 - 0.025 / 72)


def alternate(groups, initial, zones, tape, adaptive):
    """E0 updates source weights. Only Q25 gets the exploration bonus."""
    evidence = [0.5] * 8
    n, s = [0] * 8, [0] * 8
    history = []
    for cue, rewards in tape:
        tail = history[-4:]
        guard = (sum(tail) + 1) / (len(tail) + 2)
        values = []
        for i, g in enumerate(groups):
            t = (s[g] + 1) / (n[g] + 2)
            u = (s[g] + 2 * initial[g]) / (n[g] + 2)
            w = evidence[g] if adaptive else 0.25
            rate = t if initial[g] == 0.5 else (1 - w) * t + w * u
            if not adaptive:
                rate += 0.25 / math.sqrt(n[g] + 1)
            danger = guard if zones[i] == cue else 1 - guard
            values.append(rate * (4 - 3 * danger))
        a = values.index(max(values))
        yield str(a)
        g = groups[a]
        hit = rewards[a] != -2
        if adaptive:
            t = (s[g] + 1) / (n[g] + 2)
            u = (s[g] + 2 * initial[g]) / (n[g] + 2)
            left = evidence[g] * (u if hit else 1 - u)
            right = (1 - evidence[g]) * (t if hit else 1 - t)
            evidence[g] = left / (left + right)
        if hit:
            history.append((rewards[a] < 0) == (zones[a] == cue))
        s[g] += hit
        n[g] += 1


def replay(case, old, new):
    label, (e25, q0) = prior.check(old, case)
    _, prefix, groups, initial, zones, stages = case
    fields = new.decode("ascii").rstrip("\n").split("\t")
    require(
        new.endswith(b"\n") and len(fields) == 10 and fields[:8] == prefix,
        "setup or pairing",
    )
    result = {"e25": e25, "q0": q0}
    for name, field in zip(("e0", "q25"), fields[8:], strict=True):
        path = "".join(
            x
            for i in range(0, 384, 48)
            for x in alternate(groups, initial, zones, stages[i : i + 48], name == "e0")
        )
        require(field.rsplit(",", 1)[-1] == path, f"decision in {name}")
        result[name] = score(field, stages, 48)
    return label, result


@lru_cache
def upper(k):
    require(0 <= k <= 384, "loss count")
    if k == 384:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        cdf = math.fsum(
            math.comb(384, i) * p**i * (1 - p) ** (384 - i) for i in range(k + 1)
        )
        if cdf > 0.025 / 48:
            lo = p
        else:
            hi = p
    return hi


def estimate(cell, name, raw):
    require(len(raw) == 768, "history count")
    d = [x / 384 for x in raw]
    # Each difference between two policies can be anywhere from -4 to 4 per stage.
    radius = (
        4 * (2 if name == "interaction" else 1) * (2 if cell in ("AE", "BE") else 1)
    )
    slack = radius * math.sqrt(2 * math.log(72 / 0.025) / 768)
    a, b = st.fmean(d[:384]), st.fmean(d[384:])
    mean = st.fmean(d)
    se = math.sqrt((st.variance(d[::2]) + st.variance(d[1::2])) / 1536)
    lower, upper = mean - Z * se, mean + Z * se
    positive = se > 0 and min(a, b, lower) > 0
    negative = se > 0 and max(a, b, upper) < 0
    direction = int(positive) - int(negative)
    return direction, row(
        cell,
        name,
        mean,
        lower,
        upper,
        se,
        a,
        b,
        st.fmean(d[::2]),
        st.fmean(d[1::2]),
        sum(x > 0 for x in d),
        d.count(0),
        sum(x < 0 for x in d),
        min(d),
        direction,
        mean - slack,
        mean + slack,
    )


def subtract(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def tables(data):
    contrasts = row(
        "cell",
        "contrast",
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
        "direction",
        "bounded_lower",
        "bounded_upper",
    )
    risks = row(
        "cell",
        "contrast",
        "high_severe",
        "low_severe",
        "high_upper",
        "low_upper",
        "severe_tapes",
        "worst_tape",
        "reverse_high_severe",
        "reverse_low_severe",
        "reverse_severe_tapes",
        "reverse_worst_tape",
    )
    summary = row(
        "cell", "e0", "e25", "q0", "q25", "original", "rule_average", "bonus_average"
    )
    values = {}
    for cell in prior.CELLS:
        obs = data[cell]
        require(len(obs) == 768, "cell size")
        for name, (left, right) in PAIRS.items():
            d = [x[left].total - x[right].total for x in obs]
            values[cell, name] = d
            severe = [sum(v < -96 for v in d[i::2]) for i in (0, 1)]
            tapes = [
                a - b
                for x in obs
                for a, b in zip(x[left].tapes, x[right].tapes, strict=True)
            ]
            risks += row(
                cell,
                name,
                *severe,
                *(upper(k) for k in severe),
                sum(v < -12 for v in tapes),
                min(tapes),
                *(sum(v > 96 for v in d[i::2]) for i in (0, 1)),
                sum(v > 12 for v in tapes),
                -max(tapes),
            )
        d = subtract(values[cell, "rule25"], values[cell, "rule0"])
        require(
            all(
                x == y
                for x, y in zip(
                    d,
                    subtract(values[cell, "bonus_e"], values[cell, "bonus_q"]),
                    strict=True,
                )
            ),
            "interaction identity",
        )
        values[cell, "interaction"] = d
        e, f, q, r = (
            st.fmean(x[k].total for x in obs) / 384 for k in ("e0", "e25", "q0", "q25")
        )
        summary += row(
            cell, e, f, q, r, f - q, (e - q + f - r) / 2, (f - e + r - q) / 2
        )
    for m in ("AE", "BE"):
        for name in ("rule0", "rule25", "interaction"):
            values[m, name] = subtract(
                values[m + "_split", name], values[m + "_together", name]
            )
    require(len(values) == 36, "contrast family")
    direction = {}
    for key, d in values.items():
        direction[key], line = estimate(*key, d)
        contrasts += line
    decision = row("bonus", "ae", "be", "both")
    for bonus, name in [(0, "rule0"), (0.25, "rule25")]:
        tests = [
            direction[m + "_split", name] == direction[m, name] == 1
            and direction[m + "_together", name] == -1
            for m in ("AE", "BE")
        ]
        decision += row(bonus, *map(int, tests), int(all(tests)))
    return {
        "summary.tsv": summary,
        "contrasts.tsv": contrasts,
        "risks.tsv": risks,
        "reversal.tsv": decision,
    }


def audit(base, records):
    runs = panels()
    missing = [
        f"{tag}/{s}.tsv.xz"
        for tag, path in (("base", base), ("records", records))
        for s, _, _ in runs
        if not (path / f"{s}.tsv.xz").is_file()
    ]
    require(not missing, "missing paired records " + ", ".join(missing))
    data = defaultdict(list)
    streams = ["", ""]
    costs = row(
        "panel",
        "histories",
        "setup",
        "decisions",
        "play",
        "scores",
        "likelihood_updates",
    )
    for split, first, n in runs:
        require(n == 384 and first % 2 == 0, "instructor balance")
        file = f"{split}.tsv.xz"
        hashes = [hashlib.sha256(), hashlib.sha256()]
        count = 0
        with lzma.open(base / file, "rb") as x, lzma.open(records / file, "rb") as y:
            for seed in range(first, first + n):
                for case in prior.cases(seed):
                    old, new = x.readline(), y.readline()
                    hashes[0].update(old)
                    hashes[1].update(new)
                    try:
                        label, res = replay(case, old, new)
                    except ValueError as exc:
                        raise ValueError(f"{split} {seed} {case[0]} {exc}") from exc
                    data[label].append(res)
                    count += 2 * 384
            require(not x.read(1) and not y.read(1), "extra records")
        costs += prior.cost(split, n, count)
        for i, h in enumerate(hashes):
            streams[i] += f"{h.hexdigest()}  {split}.tsv\n"
    require(
        streams[0] == (original.HERE / "streams.sha256").read_text(), "base streams"
    )
    return {**tables(data), "streams.sha256": streams[1], "costs.tsv": costs}


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS diagnose.py --base DIR --records DIR [--summaries NEW_DIR]"
    )
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    try:
        output = audit(args.base, args.records)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
        for name, text in output.items():
            if args.summaries:
                (args.summaries / name).write_bytes(text.encode())
            else:
                require(
                    (HERE / name).read_bytes() == text.encode(), f"mismatch in {name}"
                )
        print("Verified paired trajectories and 36 post hoc contrasts")
        print(output["reversal.tsv"], end="")
    except (ValueError, OSError, EOFError, lzma.LZMAError) as exc:
        raise SystemExit(f"Factorial audit failed. {exc}") from exc


if __name__ == "__main__":
    main()
