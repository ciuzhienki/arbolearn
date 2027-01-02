"""Exact once-rounded stop positions for two fixed 32-episode policies."""

import csv
from collections import defaultdict
from fractions import Fraction as F

from traces import HEADER, TASKS

N = 32
CASES = ("direct", "pairs", "direct_both", "alternating")
SCOPES = ("task", "initial")
COSTS = ("episodes", "real", "model", "leaves")


def read(path):
    groups = defaultdict(list)
    with path.open() as fp:
        data = csv.DictReader(fp)
        assert data.fieldnames == HEADER
        for row in data:
            key = (
                row["panel"],
                row["task"],
                int(row["seed"]),
                int(row["test"]),
                int(row["validation"]),
            )
            group = groups[key]
            assert int(row["id"]) == len(group)
            group.append(row)
    assert all(len(rows) == N for rows in groups.values())
    return groups


def orders(method):
    if method.startswith("direct"):
        for b in range(N + 1):
            yield N, b
    else:
        yield 0, 0
        for j in range(1, N + 1):
            if method == "alternating":
                yield j, j - 1
            yield j, j


def cert(dlo, dhi, slo, shi):
    if dlo >= shi:
        return 0
    if slo > dhi:
        return 1
    return None


def endpoints(low, high, observations):
    l = sum(low)
    h = sum(high)
    yield float(l / N), float(h / N)
    for a, b, x in zip(low, high, observations, strict=True):
        assert a <= x <= b
        l += x - a
        h += x - b
        yield float(l / N), float(h / N)


def brute(rewards, lo, hi, done):
    # Fill each unseen visit with its endpoint and round the final mean once.
    return tuple(float(sum(rewards[:done] + tail[done:]) / N) for tail in (lo, hi))


def choose(records, scope, method):
    assert method in CASES and scope in SCOPES and len(records) == N
    field = "task_" if scope == "task" else ""

    def parse(k):
        return [F(float(row[k])) for row in records]

    low, high = parse(field + "lower"), parse(field + "upper")
    a, b = parse("direct_reward"), parse("search_reward")
    da = list(endpoints(low, high, a))
    sb = list(endpoints(low, high, b))
    assert da[-1][0] == da[-1][1] and sb[-1][0] == sb[-1][1]
    pick = int(sb[-1][0] > da[-1][0])
    assert all(int(x["pick"]) == pick for x in records)
    prev = None
    for j, k in orders(method):
        bounds = (*da[j], *sb[k])
        choice = cert(*bounds)
        if choice is None or (method == "direct" and choice == 1 and k < N):
            prev = (j, k)
            continue
        assert choice == pick
        assert bounds == (*brute(a, low, high, j), *brute(b, low, high, k))
        if prev is not None:
            previous = cert(
                *brute(a, low, high, prev[0]), *brute(b, low, high, prev[1])
            )
            assert previous is None or (method == "direct" and previous == 1)
        return {
            "pick": pick,
            "direct": j,
            "search": k,
            "dlo": bounds[0],
            "dhi": bounds[1],
            "slo": bounds[2],
            "shi": bounds[3],
        }
    raise AssertionError("final means did not settle")


def costs(rows, j=N, k=N):
    return {
        "episodes": j + k,
        "real": sum(int(x["direct_steps"]) for x in rows[:j])
        + sum(int(x["search_steps"]) for x in rows[:k]),
        "model": sum(int(x["model_steps"]) for x in rows[:k]),
        "leaves": sum(int(x["leaf_rows"]) for x in rows[:k]),
    }


def study(groups):
    result = []
    for (p, task, seed, test, valid), rows in groups.items():
        for scope in SCOPES:
            for method in CASES:
                ch = choose(rows, scope, method)
                result.append(
                    {
                        "panel": p,
                        "task": task,
                        "seed": seed,
                        "test": test,
                        "validation": valid,
                        "scope": scope,
                        "rule": method,
                        **ch,
                        **costs(rows, ch["direct"], ch["search"]),
                        **{"full_" + key: value for key, value in costs(rows).items()},
                    }
                )
    return result


def totals(rows):
    out = {
        "n": len(rows),
        "picked_search": sum(r["pick"] for r in rows),
        "ended_early": sum(r["episodes"] < 64 for r in rows),
        "cert_direct": sum(r["episodes"] < 64 and not r["pick"] for r in rows),
        "direct": sum(r["direct"] for r in rows),
        "search": sum(r["search"] for r in rows),
    }
    for key in COSTS:
        full = sum(r["full_" + key] for r in rows)
        actual = sum(r[key] for r in rows)
        out[key] = actual
        out["full_" + key] = full
        out["saved_" + key] = full - actual
        out["percent_" + key] = 100 * (full - actual) / full
    return out


def summarize(data):
    for p in ["pilot", "c", "d", "pooled"]:
        block = [
            r
            for r in data
            if r["panel"] == p or (p == "pooled" and r["panel"] in ("c", "d"))
        ]
        if not block:
            continue
        for task in TASKS:
            for scope in SCOPES:
                for rule in CASES:
                    sample = [
                        r
                        for r in block
                        if r["task"] == task
                        and r["scope"] == scope
                        and r["rule"] == rule
                    ]
                    if sample:
                        yield {
                            "panel": p,
                            "task": task,
                            "scope": scope,
                            "rule": rule,
                            **totals(sample),
                        }


def save(path, rows):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
