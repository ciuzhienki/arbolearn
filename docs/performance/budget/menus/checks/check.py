"""Audit the fixed root checks, paired effects, and counterfactual costs."""

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from confirm import PRIZE
from depth import EPS, TASKS, mean_se, side
from tail import TEST

HEADER = (
    "checks_root,block,task,stream,offset,fit_seed,eval_seed,draw_seed,width,"
    "prefix_visits,prefix_rows,visits,rows,prefix,full,greedy,draw16,veto,model,critic,"
    "model_prefix,model_full,critic_prefix,critic_full,model_min,critic_min,"
    "draw_prefix,draw_full,draws,veto_draws,cache_rows,cache_terms,prefix_regret,full_regret,full_minus_prefix"
)
INDEX = "block,task,stream,offset,prefix,full,greedy,draw16,veto,model,critic,lower,full_minus_prefix"
RULES = ("prefix", "full", "draw16", "veto", "model", "critic")
PAIRS = (
    ("full", "prefix"),
    *((a, b) for a in RULES[2:] for b in ("prefix", "full")),
    ("veto", "draw16"),
    ("critic", "model"),
)
RANDOM = (
    ("veto", "skip"),
    ("veto", "cancel"),
    ("model", "switch"),
    ("critic", "switch"),
)
COSTS = (
    "initial",
    "prefix_visits",
    "prefix_rows",
    "visits",
    "rows",
    "draws",
    "veto_draws",
    "sim_steps",
    "veto_steps",
    "bernoulli",
    "veto_bernoulli",
    "cache_rows",
    "cache_terms",
)
COUNTS = ("disagree", "third", "skipped", "accepted", "canceled", "lower")


def records(path):
    with path.open(encoding="utf-8") as log:
        header = False
        for line in log:
            if line.rstrip().endswith(HEADER):
                assert not header
                header = True
            elif line.startswith("checks_"):
                assert header
                yield line.rstrip().split(",")
            elif line.startswith("test result:"):
                assert line.startswith("test result: ok.")
        assert header


def root(row, key, cases, work):
    block, task, stream, offset = key
    fit = (
        0x6368_6563_0000_0000
        + block * 10_000_000
        + TASKS.index(task) * 1_000_000
        + stream * 4096
    )
    seed = fit + 1024 + offset
    assert row[:8] == list(map(str, ("checks_root", *key, fit, seed, seed | (1 << 63))))
    width, pv, pr, fv, fr, p, f, g, d, v, m, c = map(int, row[8:20])
    a, b, u, w, low, other = map(float, row[20:26])
    draws, veto, cache_rows, terms = map(int, row[28:32])
    x, y, delta = map(float, row[32:])
    assert all(map(math.isfinite, (a, b, u, w, low, other, x, y, delta)))
    assert x >= 0 and y >= 0 and delta == y - x
    slots = 8 if task == "Contracts" else 4
    assert 1 <= width <= cache_rows == slots and slots <= terms <= 16 * slots
    assert all(0 <= z < slots for z in (p, f, g)) and len({p, f, g}) <= width
    live = int(width > 1)
    assert (pv, fv) == (8 * live, 128 * live)
    assert live <= pr <= pv and pr <= fr <= pr + fv - pv
    assert low <= b or math.isclose(low, b, abs_tol=1e-12, rel_tol=1e-12)
    assert other <= w or math.isclose(other, w, abs_tol=1e-12, rel_tol=1e-12)
    assert (m, c) == (f if b > a else p, f if w > u else p)
    if task == "Contracts":
        assert (a, b, low) == (u, w, other) and terms == slots
    if p == f:
        assert (a, u, x) == (b, w, y) and d == p and row[26:28] == ["-", "-"]
    else:
        left, right = map(float, row[26:28])
        assert math.isfinite(left) and math.isfinite(right)
        assert d == (f if right > left else p)
        if task == "Contracts":
            for mean in (left, right):
                assert (
                    0 <= mean <= PRIZE and mean == round(mean * 16 / PRIZE) * PRIZE / 16
                )
    assert v == (p if g == p else d)
    assert draws == 32 * int(p != f) and veto == (0 if g == p else draws)
    lower = p != f and other < low
    if p != f or g != f:
        cases.append([*key, p, f, g, d, v, m, c, int(other < low), row[-1]])
    extra = int(task == "Contracts")
    costs = (
        live,
        pv,
        pr,
        fv,
        fr,
        draws,
        veto,
        draws * (1 + extra),
        veto * (1 + extra),
        draws * extra,
        veto * extra,
        cache_rows,
        terms,
    )
    work.update(dict(zip(COSTS, costs, strict=True)))
    work.update(
        disagree=p != f,
        third=p != f and g not in (p, f),
        skipped=p != f and g == p,
        accepted=d != p,
        canceled=d != v,
        lower=lower,
    )
    actions = dict(zip(RULES, (p, f, d, v, m, c), strict=True))
    return actions, {k: x if z == p else y for k, z in actions.items()}, lower


def random_controls(cost, amounts, changes):
    # Conditional on the observed counts, each member of the random
    # subset has the same marginal inclusion probability.
    def fraction(k, n):
        assert 0 <= k <= n
        return k / n if n else 0.0

    d, a = cost["disagree"], cost["accepted"]
    gain = amounts["draw16", "prefix", "all"]
    yield (1 - fraction(cost["skipped"], d)) * gain
    yield (1 - fraction(cost["canceled"], a)) * gain
    for rule in ("model", "critic"):
        yield fraction(changes[rule], d) * amounts["full", "prefix", "all"]


def block_stats(rows, block, task, cases, summary, costs):
    per_fit = defaultdict(list)
    stats = Counter()
    worst = {}
    total = Counter()
    for stream in range(32):
        work = Counter()
        amounts = Counter()
        changes = Counter()
        for offset in range(TEST):
            key = (block, task, stream, offset)
            action, regret, lower = root(next(rows), key, cases, work)
            for rule in RULES:
                changes[rule] += action[rule] != action["prefix"]
            for policy, ref in PAIRS:
                delta = regret[policy] - regret[ref]
                strata = ["all"]
                if (policy, ref) == ("critic", "model"):
                    strata.append("lower" if lower else "other")
                for stratum in strata:
                    pair = policy, ref, stratum
                    stats[pair, "roots"] += 1
                    stats[pair, "changed"] += action[policy] != action[ref]
                    stats[pair, side(delta)] += 1
                    stats[pair, "saved"] += max(-delta, 0.0)
                    stats[pair, "missed"] += max(delta, 0.0)
                    amounts[pair] += delta
                    if delta > EPS and delta > worst.get(pair, (0.0,))[0]:
                        worst[pair] = delta, f"{stream}/{offset}"
        assert changes["draw16"] == work["accepted"]
        assert changes["veto"] == work["accepted"] - work["canceled"]
        for (policy, ref), expected in zip(
            RANDOM, random_controls(work, amounts, changes), strict=True
        ):
            amounts[policy, ref, "all"] = amounts[policy, "prefix", "all"] - expected
        total.update(work)
        for pair in comparisons():
            per_fit[pair].append(amounts[pair] / TEST)

    n = 32 * TEST
    costs.append(
        [block, task, *(total[k] for k in COUNTS), *(total[k] / n for k in COSTS)]
    )
    for pair, values in per_fit.items():
        policy, ref, stratum = pair
        direct = (policy, ref) in PAIRS
        details = [
            stats[pair, k]
            for k in ("roots", "changed", "win", "tie", "loss", "saved", "missed")
        ]
        details.extend(worst.get(pair, (0.0, "")))
        if not direct:
            details = [""] * len(details)
        summary.append([block, task, policy, ref, stratum, *mean_se(values), *details])


def comparisons():
    for a, b in (*PAIRS, *RANDOM):
        yield a, b, "all"
    for subset in ("lower", "other"):
        yield "critic", "model", subset


def check_csv(name, table, write):
    path = HERE / f"{name}.csv"
    formatted = [
        [f"{v:.10g}" if isinstance(v, float) else str(v) for v in row] for row in table
    ]
    if write:
        with path.open("w", encoding="utf-8", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(formatted)
    with path.open(encoding="utf-8") as data:
        for expected, stored in zip(formatted, csv.reader(data), strict=True):
            assert expected == stored, (expected, stored)
    print(name, len(table) - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    rows = records(args.log)
    cases = [INDEX.split(",")]
    costs = [["block", "task", *COUNTS, *COSTS]]
    summary = [
        [
            "block",
            "task",
            "rule",
            "reference",
            "stratum",
            "delta",
            "se",
            "roots",
            "changed",
            "wins",
            "ties",
            "losses",
            "saved",
            "missed",
            "worst",
            "case",
        ]
    ]
    for block in range(2):
        for task in TASKS:
            block_stats(rows, block, task, cases, summary, costs)
    assert next(rows, None) is None
    check_csv("cases", cases, args.write_index)
    check_csv("costs", costs, args.write_index)
    check_csv("summary", summary, args.write_index)


if __name__ == "__main__":
    main()
