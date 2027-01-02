"""Compare ranked and uniform challenges on two new blocks of agreements."""

import argparse
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

from check import EPS, TASKS, TEST, check_csv, events, mean_se, records, simulator
from means.oracle import MASK, words

ROOT = (
    "rival_root,block,task,stream,offset,seed,sim_seed,list_seed,menu,visited,"
    "prefix,full,prefix_rows,rows,ranked,random,baseline,ranked_choice,random_choice,prefix_regret"
)
ARM = "rival_arm,block,task,stream,offset,action,q,regret,sample,payoff,probability,..."
INDEX = (
    "block,task,stream,offset,menu,visited,prefix,full,ranked,random,baseline,"
    "ranked_choice,random_choice,ranked_minus_base,ranked_minus_uniform,"
    "seeded_minus_base,seeded_minus_uniform"
)
COSTS = (
    "initial,visits,prefix_rows,rows,menu_slots,unvisited,inspected,rivals,one,many,"
    "baseline_draws,extra_draws,extra_steps,extra_bernoulli"
)


class Arm(NamedTuple):
    q: float
    regret: Fraction
    sample: float | None
    means: Counter


def challenger(stream, eligible):
    # Reproduce Rng::index, including rejection of the short final range.
    n = len(eligible)
    if n == 1:
        return eligible[0]
    assert n > 0
    while True:
        product = next(stream) * n
        if (product & MASK) >= (1 << 64) % n:
            return eligible[product >> 64]


def arm(row, key, action, sampled):
    assert row[:6] == list(map(str, ("rival_arm", *key, action)))
    assert len(row) == (13 if key[1] == "Contracts" else 15)
    q, regret = map(float, row[6:8])
    assert math.isfinite(q) and 0 <= regret < math.inf
    outcomes = list(map(float, row[9:]))
    _, means = simulator(key[1], outcomes[::2], outcomes[1::2])
    if sampled:
        sample = float(row[8])
        assert sample in means
    else:
        assert row[8] == "-"
        sample = None
    return Arm(q, Fraction(regret), sample, means)


def compare(arms, p, f, ranked, random, choices):
    incumbent = arms[p]
    rivals = sorted(set(arms) - {p})
    assert ranked in rivals and random in rivals
    if p == f:
        assert ranked == max(rivals, key=lambda a: arms[a].q)
    else:
        assert rivals == [f] and ranked == random == f

    def play(action):
        return action if arms[action].sample > incumbent.sample else p

    assert choices == (p if p == f else play(f), play(ranked), play(random))
    expected = {}
    for a in rivals:
        probability, _ = events(incumbent.means, arms[a].means)
        expected[a] = incumbent.regret + probability * (
            arms[a].regret - incumbent.regret
        )
    uniform = sum(expected.values()) / len(rivals)
    baseline = incumbent.regret if p == f else expected[f]
    actual = tuple(arms[a].regret for a in choices)
    return (baseline, expected[ranked], uniform), actual


def root(rows, key, cases, cost):
    block, task, stream, offset = key
    seed = 0x7269_7661_0000_0000 + (
        block * 10_000_000
        + TASKS.index(task) * 1_000_000
        + stream * 4096
        + 1024
        + offset
    )
    row = next(rows)
    assert row[:8] == list(
        map(str, ("rival_root", *key, seed, seed | (1 << 63), seed | (1 << 59)))
    )
    assert len(row) == 20
    menu, visited, p, f, pr, fr, ranked, random = map(int, row[8:16])
    choices = tuple(map(int, row[16:19]))
    x = float(row[19])
    assert 0 <= x < math.inf
    slots = 8 if task == "Contracts" else 4
    assert 0 < menu < 1 << slots and 0 <= visited <= menu and not visited & ~menu
    assert 0 <= p < slots and 0 <= f < slots
    live = int(menu.bit_count() > 1)
    assert live <= pr <= 8 * live and pr <= fr <= pr + 120 * live
    assert (visited == 0) == (live == 0)
    available = visited if live else menu
    assert available >> p & 1 and available >> f & 1
    extra = visited.bit_count() - 1 if live and p == f else 0
    new_draws = 32 * int(extra > 0)
    coin = new_draws if task == "Contracts" else 0
    cost.update(
        initial=live,
        visits=128 * live,
        prefix_rows=pr,
        rows=fr,
        menu_slots=menu.bit_count(),
        unvisited=menu.bit_count() - available.bit_count(),
        inspected=menu.bit_count() if live and p == f else 0,
        rivals=extra,
        one=int(extra == 1),
        many=int(extra > 1),
        baseline_draws=32 * int(p != f),
        extra_draws=new_draws,
        extra_steps=new_draws + coin,
        extra_bernoulli=coin,
    )
    size = "one" if extra == 1 else "many" if extra > 1 else "none"
    if p == f and extra == 0:
        assert ranked == random == p and choices == (p, p, p)
        return size, (x, x, x), (x, x, x)

    actions = (
        sorted({p, f}) if p != f else [a for a in range(slots) if visited >> a & 1]
    )
    if p == f:
        eligible = [a for a in actions if a != p]
        assert random == challenger(words(int(row[7])), eligible)
    arms = {a: arm(next(rows), key, a, a in (p, ranked, random)) for a in actions}
    assert arms[p].regret == x
    expected, actual = compare(arms, p, f, ranked, random, choices)
    delta = [
        float(values[1] - values[i]) for values in (expected, actual) for i in (0, 2)
    ]
    if p != f:
        assert not any(delta)
    if extra == 1:
        assert delta[1] == delta[3] == 0
    cases.append([*key, menu, visited, p, f, ranked, random, *choices, *delta])
    return size, expected, actual


def panel(rows, block, task, cases, summary, costs):
    work = Counter()
    diffs = defaultdict(list)
    averages = defaultdict(list)
    for stream in range(32):
        for offset in range(TEST):
            key = block, task, stream, offset
            size, expected, actual = root(rows, key, cases, work)
            for reading, data in (("expected", expected), ("seeded", actual)):
                for policy, value in zip(
                    ("base", "ranked", "uniform"), data, strict=True
                ):
                    averages[reading, policy].append(float(value))
                for reference, index in (("base", 0), ("uniform", 2)):
                    change = float(data[1] - data[index])
                    for group in ("all", "one", "many"):
                        active = group == "all" or group == size
                        diffs[reading, reference, group].append(
                            change if active else 0.0
                        )

    costs.append([block, task, *(work[k] for k in COSTS.split(","))])
    for (reading, reference, group), data in diffs.items():
        means = [
            math.fsum(data[i : i + TEST]) / TEST for i in range(0, len(data), TEST)
        ]
        mean, se = mean_se(means)
        if group == "all":
            gap = math.fsum(averages[reading, "ranked"]) - math.fsum(
                averages[reading, reference]
            )
            assert math.isclose(gap / len(data), mean, abs_tol=1e-12)
        maximum = max(data)
        s, i = divmod(data.index(maximum), TEST)
        summary.append(
            [
                block,
                task,
                reading,
                reference,
                group,
                mean,
                se,
                sum(d < -EPS for d in data),
                sum(d > EPS for d in data),
                math.fsum(d for d in data if d < 0),
                math.fsum(d for d in data if d > 0),
                max(maximum, 0),
                f"{s}/{i}" if maximum > 0 else "",
            ]
        )
    return [
        [block, task, reading, name, math.fsum(data) / len(data)]
        for (reading, name), data in averages.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    rows = records(args.log, ROOT, ARM)
    cases = [INDEX.split(",")]
    costs = [["block", "task", *COSTS.split(",")]]
    summary = [
        [
            "block",
            "task",
            "reading",
            "reference",
            "group",
            "mean",
            "se",
            "wins",
            "losses",
            "negative",
            "positive",
            "worst",
            "case",
        ]
    ]
    averages = [["block", "task", "reading", "policy", "regret"]]
    for block in range(2):
        for task in TASKS:
            averages.extend(panel(rows, block, task, cases, summary, costs))
    assert next(rows, None) is None
    check_csv("rival-cases", cases, args.write_index)
    check_csv("rival-costs", costs, args.write_index)
    check_csv("rival-summary", summary, args.write_index)
    check_csv("rival-regret", averages, args.write_index)


if __name__ == "__main__":
    main()
