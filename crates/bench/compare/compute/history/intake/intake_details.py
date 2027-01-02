"""Describe per-start errors and the work needed by a single deployment choice."""

import itertools
import math
from array import array
from statistics import fmean

from intake_data import BUDGETS, FAMILIES, MASKS, METHODS, SCHEDULE, require, w
from intake_results import EPS, view

PAIRS = (
    ("R", "K"),
    ("R", "D"),
    *(("D", k) for k in ("I", "Y", "B", "A", "H", "local")),
)
STARTS = tuple(dict.fromkeys(itertools.chain.from_iterable(PAIRS)))


def returns(laws, policy):
    n = len(policy)
    values = array("d", [0.0]) * n
    require(3 * n == len(laws), "return positions")
    for i in reversed(range(n)):
        p, r, b = laws[3 * i + policy[i]]
        v = r + b * p
        if i % 6 < 4:
            j = 2 * (i // 2) + 2
            v += 0.95 * (values[j] * (1 - p) + values[j + 1] * p)
        values[i] = v
    return values


def individual(actions, laws, choices, expected):
    values = {}
    for name in STARTS:
        group, index = choices[name]
        pi = actions[group][index]
        values[name] = returns(laws[0], pi[30:126]), returns(laws[1], pi[:30])
        require(
            all(
                abs(fmean(actual) - target) < 1e-10
                for actual, target in zip(values[name], expected[name], strict=True)
            ),
            "start totals",
        )
    return values


def tails(rows):
    data = [
        (
            "view",
            "start",
            "n",
            "tail_n",
            *(
                a + "_" + b + "_" + s
                for a, b in PAIRS
                for s in ("min", "tail", "severe")
            ),
        )
    ]
    for key in ("changed", "smooth", "anchors"):
        subset = view(rows, key)
        n = len(subset)
        k = math.ceil(n / 20)
        endpoint = int(key == "anchors")
        for j in range(30 if endpoint else 96):
            summary = [key, j, n, k]
            for a, b in PAIRS:
                diff = sorted(
                    x.starts[a][endpoint][j] - x.starts[b][endpoint][j] for x in subset
                )
                summary.extend(
                    (diff[0], fmean(diff[:k]), sum(v <= -0.025 + EPS for v in diff))
                )
            data.append(summary)
    return w.text(data)


def standalone(fixed, choose):
    """Report useful payload bytes. An archived model ring need not exist in deployment."""
    result = [
        (
            "family",
            "visible",
            "updates",
            "schedule",
            "method",
            "readout",
            "anchor_labels",
            "probe_labels",
            "train_reads",
            "repeated_reads",
            "adam_steps",
            "copies",
            "online",
            "target_anchor",
            "target_probe",
            "pushes",
            "rank_predictions",
            "rank_backups",
            "plan_backups",
            "active_model_B",
            "adam_B",
            "target_B",
            "cache_B",
            "history_B",
            "replay_B",
            "totals_B",
            "deploy_B",
            "neural_per_decision",
        )
    ]
    for family, m, t, schedule in itertools.product(FAMILIES, MASKS, BUDGETS, SCHEDULE):
        options = choose(
            (family, m, t), schedule, dict.fromkeys(("I", "Y"), [0.0] * 19), fixed
        )
        for method, (group, j) in options.items():
            short = t - 84
            if group == "H":
                rule = w.TABLES[j]
                q = 18 if rule == "pooled" else 108
                stored = (
                    8
                    * {"local": 114, "quadratic": 54, "pooled": 18, "smooth": 114}[rule]
                )
                row = [
                    rule,
                    short * 30,
                    2520,
                    *([0] * 10),
                    q,
                    *([0] * 6),
                    108 * 12,
                    stored,
                    0,
                ]
            else:
                rank = {"I7": 7, "I": 19, "Y": 19}.get(method, 0)
                rule = f"rank{rank}" if rank else METHODS[j]
                steps = short if group == "I" else t
                replay = 2520 if group == "Y" else 0
                extra = 4 * (9 if schedule == "early" else 6) if group == "D" else 0
                pushes = min(rank, 10) * 9 if rank else (9 if j < 10 else 0)
                if method == "R" and schedule == "late":
                    pushes = 6
                copies = steps // 28
                cache = 720 + 144 * int(group in ("D", "A"))
                row = [
                    rule,
                    (t if group == "B" else short) * 30,
                    0 if group == "B" else 2520,
                    steps * 30,
                    replay,
                    steps,
                    copies,
                    30 * steps,
                    20 * (copies + 1),
                    extra,
                    pushes,
                    rank * 6,
                    rank * 6,
                    0,
                    1816,
                    3632,
                    1816,
                    cache,
                    max(rank, 1) * 1816,
                    replay * 10,
                    216 if rank else 0,
                    1816,
                    1,
                ]
            require(
                len(row) == len(result[0]) - 5 and row[1] + row[2] == 30 * t,
                "standalone budget",
            )
            result.append((family, m, t, schedule, method, *row))
    return w.text(result)
