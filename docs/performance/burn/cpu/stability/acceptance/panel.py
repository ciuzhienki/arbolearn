"""Validate, anonymize and score the locked checkpoint trial in separate processes."""

import csv
import math
import statistics as st
import sys
from collections import Counter

import accept
from trial import COUNT, write

TOL = 1e-9
TASKS = ("lake", "cliff", "inventory")
LOW = 1460330


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ordered(rows):
    keys = [
        (t, d, m)
        for t in TASKS
        for a in range(LOW, LOW + 128, 2)
        for d in (a, a + 1)
        for m in (a, a + 1)
    ]
    index = {(r["task"], int(r["data_seed"]), int(r["model_seed"])): r for r in rows}
    assert set(index) == set(keys) and len(index) == len(rows) == COUNT
    return [index[key] for key in keys]


def strip(rows):
    return [
        dict(case=str(i), **{k: r[k] for k in accept.FIELDS[1:]})
        for i, r in enumerate(rows)
    ]


def sign(x):
    return int(x > TOL) - int(x < -TOL)


def join(rows, choices):
    for i, (r, c) in enumerate(zip(rows, choices, strict=True)):
        assert int(c["case"]) == i and c["task"] == r["task"]
        assert c["offer"] in ("0", "35", "128")
        assert {c["ordinary"], c["proposed"]} <= {c["offer"], "512"}
        pair = (int(r["data_seed"]) - LOW) // 2
        split = "shared" if r["data_seed"] == r["model_seed"] else "crossed"

        def gain(metric, rule, row=r, choice=c):
            return float(row[metric + "_" + choice[rule]]) - float(row[metric + "_512"])

        a, b = gain("start", "ordinary"), gain("start", "proposed")
        ua, ub = gain("mean", "ordinary"), gain("mean", "proposed")
        assert all(math.isfinite(x) for x in (a, b, ua, ub))
        yield {
            "case": i,
            "task": r["task"],
            "pair": pair,
            "split": split,
            "ordinary": a,
            "proposed": b,
            "difference": b - a,
            "sign": sign(b - a),
            "new_loss": int(sign(b) < 0 and c["ordinary"] == "512"),
            "uniform_difference": ub - ua,
            "ordinary_switch": int(c["ordinary"] != "512"),
            "proposed_switch": int(c["proposed"] != "512"),
        }


def summarize(results):
    for task in TASKS:
        for split in ("shared", "crossed"):
            g = [x for x in results if x["task"] == task and x["split"] == split]
            blocks = [[x["difference"] for x in g if x["pair"] == i] for i in range(64)]
            assert all(len(b) == 2 for b in blocks)
            r = {
                "task": task,
                "split": split,
                "cluster_se": st.stdev(map(st.fmean, blocks)) / 8,
            }
            for k in ("ordinary", "proposed", "difference"):
                values = [x[k] for x in g]
                r[k] = st.fmean(values)
                r[k + "_wins"] = sum(x > TOL for x in values)
                r[k + "_losses"] = sum(x < -TOL for x in values)
                r[k + "_mean_shortfall"] = st.fmean(max(0.0, -x) for x in values)
            for k in ("ordinary_switch", "proposed_switch", "new_loss"):
                r[k] = sum(x[k] for x in g)
            r["uniform_difference"] = st.fmean(x["uniform_difference"] for x in g)
            yield r


def sign_test(sums):
    wins = sum(s > 0 for s in sums)
    losses = sum(s < 0 for s in sums)
    n = wins + losses
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
    return {"wins": wins, "losses": losses, "ties": len(sums) - n, "p": p, "holm": ""}


def adjust(tests):
    prior = 0.0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        prior = max(prior, min(1.0, (len(tests) - i) * t["p"]))
        t["holm"] = prior


def report(results, summary):
    sums = {"all": Counter()}
    for t in TASKS:
        sums[t] = Counter()
    for x in results:
        for t in ("all", x["task"]):
            sums[t][x["pair"]] += x["sign"]
    tests = [
        {"task": k, **sign_test([block[i] for i in range(64)])}
        for k, block in sums.items()
    ]
    adjust(tests[1:])
    write(
        "blocks", [{"pair": i, **{t: s[i] for t, s in sums.items()}} for i in range(64)]
    )
    write("tests", tests)
    passed = tests[0]["p"] <= 0.05 and all(
        t["holm"] <= 0.05 for t in tests if t["task"] in ("lake", "inventory")
    )
    for x in summary:
        passed &= x["new_loss"] == 0
        passed &= (
            x["difference"] >= -TOL if x["task"] == "cliff" else x["difference"] > 0
        )
    print("advance" if passed else "retain ordinary")


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    archived = ordered(read(path))
    policies = strip(archived)
    if mode == "strip":
        write("policies", policies)
    elif mode == "score":
        assert policies == read("new-policies.csv")
        audit = read("new-choices.csv")
        outcomes = list(join(archived, audit))
        summary = list(summarize(outcomes))
        write("outcomes", outcomes)
        write("summary", summary)
        report(outcomes, summary)
        print("float disagreements", sum(int(c["float_disagreement"]) for c in audit))
    else:
        raise SystemExit("Expected strip or score")
