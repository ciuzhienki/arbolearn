"""Check the frozen joins and sign tests, then evaluate the changed policies by state."""

import csv
import math
from collections import Counter
from statistics import fmean, stdev

from accept import SUPPORT, log_evidence, policy, rollout, step
from support import NOISE
from trial import tapes


def read(name):
    with open(name + ".csv", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12), (x, y)


def state_returns(record, n):
    """Use the true outcome probabilities only after all decisions have been saved."""
    task = record["task"]
    probabilities = {
        "lake": (1 / 3,) * 3,
        "cliff": (1.0,),
        "inventory": (0.1, 0.25, 0.35, 0.2, 0.1),
    }
    graph = {}
    for s, a in policy(task, record["policy_" + n]).items():
        graph[s] = [
            (p, *step(task, s, a, u))
            for u, p in zip(NOISE[task], probabilities[task], strict=True)
        ]
    value = dict.fromkeys(graph, 0.0)
    for _ in range(256):
        value = {
            s: sum(p * (reward + 0.95 * value.get(j, 0.0)) for p, j, reward in edges)
            for s, edges in graph.items()
        }
    close(record["start_" + n], value[SUPPORT[task][0]])
    close(record["mean_" + n], fmean(value.values()))
    return value


def missed_gain(record, choice):
    """Replay the two paths separately for the missed Lake improvement."""
    task = record["task"]
    start, lo, hi = SUPPORT[task]
    a, b = (policy(task, record["policy_" + k]) for k in (choice["offer"], "512"))
    deltas = [
        rollout(task, a, stream, start)[0] - rollout(task, b, stream, start)[0]
        for stream in tapes(int(choice["case"]), 1, 128)
    ]
    close(choice["mean_delta"], fmean(deltas))
    for width in (hi - lo, float(choice["max_loss"])):
        print(
            "Lake 217",
            "loss bound",
            width,
            "evidence",
            math.exp(log_evidence(deltas, width)),
        )


def check_rows():
    tasks = list(SUPPORT)
    records = sorted(
        read("traj"),
        key=lambda x: (
            tasks.index(x["task"]),
            int(x["data_seed"]),
            int(x["model_seed"]),
        ),
    )
    changes = []
    signs = {t: Counter() for t in ["all", *tasks]}
    rows = zip(records, read("new-choices"), read("new-outcomes"), strict=True)
    for i, (record, choice, outcome) in enumerate(rows):
        assert choice["case"] == outcome["case"] == str(i)
        task = record["task"]
        assert task == choice["task"] == outcome["task"]
        pair = i % 256 // 4
        a = 1460330 + 2 * pair
        assert (int(record["data_seed"]), int(record["model_seed"])) == (
            a + i % 4 // 2,
            a + i % 2,
        )
        old, new = choice["ordinary"], choice["proposed"]
        assert {old, new} <= {"512", choice["offer"]}
        for metric, key in (("start", "difference"), ("mean", "uniform_difference")):
            close(
                outcome[key],
                float(record[metric + "_" + new]) - float(record[metric + "_" + old]),
            )
        d = float(outcome["difference"])
        sign = int(d > 1e-9) - int(d < -1e-9)
        assert sign == int(outcome["sign"])
        for key in ("all", task):
            signs[key][pair] += sign
        if i == 217:
            missed_gain(record, choice)
        if old != new:
            before, after = state_returns(record, old), state_returns(record, new)
            worst = min((after[s] - v, s) for s, v in before.items())
            print(
                i,
                task,
                "states hurt",
                sum(after[s] < v - 1e-9 for s, v in before.items()),
                "worst state",
                worst[1],
                "change",
                round(worst[0], 6),
            )
        changes.append(d)
    assert len(changes) == 768
    for r in read("new-summary"):
        start = tasks.index(r["task"]) * 256
        a, b = (0, 3) if r["split"] == "shared" else (1, 2)
        pairs = [
            (changes[i + a] + changes[i + b]) / 2 for i in range(start, start + 256, 4)
        ]
        close(r["difference"], fmean(pairs))
        close(r["cluster_se"], stdev(pairs) / 8)
    return signs


def check_signs(signs):
    tests = {r["task"]: r for r in read("new-tests")}
    for task, counts in signs.items():
        votes = [counts[i] for i in range(64)]
        wins = sum(x > 0 for x in votes)
        losses = sum(x < 0 for x in votes)
        assert [int(tests[task][k]) for k in ("wins", "losses", "ties")] == [
            wins,
            losses,
            64 - wins - losses,
        ]
        # Convolve fair coin counts independently of the binomial sum in panel.py.
        mass = [1]
        for _ in range(wins + losses):
            mass = [a + b for a, b in zip([0, *mass], [*mass, 0], strict=True)]
        close(tests[task]["p"], sum(mass[wins:]) / sum(mass))
    values = [float(tests[t]["p"]) for t in SUPPORT]
    for task in SUPPORT:
        p = float(tests[task]["p"])
        close(
            tests[task]["holm"],
            min(1.0, max(x * sum(v >= x for v in values) for x in values if x <= p)),
        )


if __name__ == "__main__":
    check_signs(check_rows())
    print("Verified 768 comparisons, paired errors and adjusted sign tests.")
