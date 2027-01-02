"""Summarize the offline paired check. See docs/performance/budget/verification/visibility.md."""

import argparse
import csv
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from action_cross import EPS, FITS, GAMMA, KEY, TASKS, require, summarize
from slot_cross import check_moves, count

PANELS = (9030, 9031)
PAIRS = ("sm", "sc", "cm", "rc")
N = 128
WORK = ["roots", "draws", "checks", "assembly", "prefix"]
TEXT = [
    "vote_a",
    "vote_b",
    "r_mask",
    "rival",
    "s_moves",
    "m_moves",
    "c_moves",
    "r_moves",
]
ROWS = [f"{p}_rows" for p in "mcrak"]
HEADER = [
    *KEY,
    *WORK,
    *TEXT,
    *(f"{p}_j" for p in "smcrak"),
    *ROWS,
    *(
        f"{pair}_{metric}"
        for pair in PAIRS
        for metric in ("action", "reward", "variance", "steps")
    ),
]


def parse(field, text):
    if field == "task" or field in TEXT:
        return text
    if field in ("panel", "seed", *WORK, *ROWS):
        return count(text)
    x = float(text)
    require(math.isfinite(x), "nonfinite score or moment")
    return x


def check_route(x):
    task = x["task"]
    require(task in TASKS, "unknown task")
    states, _, draws, _ = TASKS[task]
    require(x["roots"] == len(states) and x["draws"] == draws, "invalid work")
    for name in ("s_moves", "m_moves", "c_moves", "r_moves", "rival"):
        check_moves(x[name], task)
    codes = zip(x["vote_a"], x["vote_b"], x["r_mask"], x["r_moves"], strict=True)
    for i, (a, b, job, chosen) in enumerate(codes):
        if i not in states:
            require(
                (a, b, job) == (".", ".", "f" if task == "Contracts" else "x"),
                "forced vote",
            )
            continue
        require(a in "+-=" and b in "+-=" and x["s_moves"][i] != x["rival"][i], "vote")
        require(job == {"--": "s", "++": "m"}.get(a + b, "c"), "routing")
        require(chosen == x[job + "_moves"][i], "routed action")


def panels(stream):
    data = defaultdict(dict)
    rows = csv.reader(stream, strict=True)
    require(next(rows, None) == HEADER, "visibility header")
    for fields in rows:
        x = {key: parse(key, text) for key, text in zip(HEADER, fields, strict=True)}
        check_route(x)
        group = data[x["task"], x["panel"]]
        require(x["seed"] not in group, "duplicate fit")
        group[x["seed"]] = x
    require(
        set(data) == set(itertools.product(TASKS, PANELS)), "missing or extra panel"
    )
    for (task, panel), group in sorted(data.items()):
        start = panel * 1000
        require(
            group.keys() == set(range(start, start + FITS)), "incomplete seed panel"
        )
        yield {"task": task, "panel": panel}, [group[k] for k in sorted(group)]


def positive(mean, variance, pairs=N):
    """Strict sign probability for independent draws in {-1, 0, 1}."""
    mass = variance + mean * mean
    require(abs(mean) - EPS <= mass <= 1 + EPS, "impossible Lake moments")
    mass = min(1.0, max(abs(mean), mass))
    plus, minus, tie = (mass + mean) / 2, (mass - mean) / 2, 1 - mass
    dist = [1.0]
    for _ in range(pairs):
        padded = [0.0, 0.0, *dist, 0.0, 0.0]
        dist = [
            plus * u + tie * v + minus * w
            for u, v, w in zip(padded, padded[1:], padded[2:])
        ]
    return math.fsum(dist[pairs + 1 :])


def needed(p):
    if p >= 1:
        return 1
    return math.ceil(math.log(0.05) / math.log1p(-p)) if p else None


def minimum_pairs(cases):
    """Smallest common budget whose optimistic gain can match both fixed policies."""
    if math.fsum(d for d, _ in cases) <= 0:
        return 0
    # A perfect judge can afford to miss at most the losses it avoids.
    allowance = math.fsum(-d for d, p in cases if d < 0 or p == 0)
    partial = [(d, p) for d, p in cases if d > 0 and 0 < p < 1]
    if allowance < 0 or (allowance == 0 and partial):
        return None

    def short(n):
        def missed(p):
            if 1 - p == 1:
                return math.exp(n * math.log1p(-p))
            return (1 - p) ** n

        return math.fsum(d * missed(p) for d, p in partial) > allowance

    lo, hi = 0, 1
    while short(hi):
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if short(mid):
            lo = mid
        else:
            hi = mid
    return hi


def cliff_limit(total_return, steps):
    """Any coupling of slips under a shared independent validation clock."""
    falls = (-total_return - steps) / 99
    endings = 2 - (1 - GAMMA) * steps
    require(min(falls, endings) >= -EPS, "impossible cliff marginals")
    return min(1.0, max(0.0, falls + endings))


def effect(x, pair):
    a, b = pair
    delta = x[b + "_j"] - x[a + "_j"]
    action, reward, var, steps = (
        x[pair + "_" + k] for k in ("action", "reward", "variance", "steps")
    )
    require(
        0 <= reward <= action + EPS and 0 <= action <= 1 + EPS and var >= 0,
        "invalid moment",
    )
    require(delta * delta <= reward * (var + delta * delta) + EPS, "unobservable gain")
    same = x[a + "_moves"] == x[b + "_moves"]
    if same:
        require(steps == action == reward == delta == var == 0, "identical policies")
    else:
        require(2 <= steps <= 20 + EPS, "invalid expected steps")
    miss = (1 - min(1.0, reward)) ** N
    gain = max(0.0, delta)
    actual = None
    any_slips = None
    if x["task"] == "Lake":
        actual = delta * positive(delta, var) if delta else 0.0
    elif x["task"] == "Contracts":
        require(
            abs(reward - abs(delta) / (1 + abs(delta))) < EPS, "payment probability"
        )
        require(abs(var - abs(delta) - delta * delta) < EPS, "payment variance")
        actual = gain * (1 - miss)
    else:
        limit = 0.0 if same else cliff_limit(x[a + "_j"] + x[b + "_j"], steps)
        require(reward <= limit + EPS, "reward event exceeds marginal bound")
        any_slips = gain * (1 - (1 - limit) ** N)
    return {
        "delta": delta,
        "positive": gain,
        "steps": N * steps,
        "no_action": gain * (1 - min(1.0, action)) ** N,
        "no_reward": gain * miss,
        "below_se": gain if gain < math.sqrt(var / N) else 0.0,
        "upper": gain * (1 - miss),
        "strict": actual,
        "any_slips_upper": any_slips,
        "action95": needed(action),
        "reward95": needed(reward),
    }


def compare(rows, pair):
    values = [effect(x, pair) for x in rows]
    result = {"pair": pair}
    for key in values[0]:
        seen = [v[key] for v in values if v[key] is not None]
        result[key] = (
            (median(seen) if key.endswith("95") else fmean(seen)) if seen else None
        )
    for key in ("no_action", "no_reward", "below_se"):
        result[key] = result[key] / result["positive"] if result["positive"] else None
    result["minimum_pairs"] = minimum_pairs(
        [(v["delta"], x[pair + "_reward"]) for v, x in zip(values, rows, strict=True)]
    )
    return result


def envelope(points, cap):
    choices = [value for work, value in points if work <= cap]
    for (a, x), (b, y) in itertools.permutations(points, 2):
        if a < cap < b:
            choices.append(x + (cap - a) * (y - x) / (b - a))
    return max(choices)


def route(rows):
    gains = {p: fmean(x[p + "_j"] for x in rows) for p in "smcrak"}
    swaps = summarize(
        {
            x["seed"]: [(x["r_j"] - x["a_j"]) / 2, (y["r_j"] - y["a_j"]) / 2]
            for x, y in zip(rows[::2], rows[1::2], strict=True)
        }
    )
    result = {
        "blocks": sum("c" in x["r_mask"] for x in rows),
        "R-A": swaps["mean"],
        "R-A_se": swaps["se"],
        "omit": swaps["min_mean_omit_one"],
        "R-K": gains["r"] - gains["k"],
    }
    for rate in (0, 1, 2):

        def work(x, rate=rate):
            block = x["assembly"] + rate * 95 * x["roots"]
            return (
                x["m_rows"],
                x["c_rows"] + block,
                x["r_rows"] + x["checks"] + block * ("c" in x["r_mask"]),
            )

        m, c, r = map(fmean, zip(*(work(x) for x in rows), strict=True))
        if rate == 1:
            result.update(M=m, C=c, R=r)
        result[f"gap_{rate}"] = gains["r"] - envelope(
            [(0, gains["s"]), (m, gains["m"]), (c, gains["c"])], r
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--route", action="store_true")
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf8") as stream:
        output = []
        for group, rows in panels(stream):
            if args.route:
                output.append(group | route(rows))
            else:
                output.extend(group | compare(rows, p) for p in PAIRS)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)


if __name__ == "__main__":
    main()
