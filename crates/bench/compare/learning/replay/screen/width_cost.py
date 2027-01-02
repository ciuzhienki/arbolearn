"""Rebuild paired measurements and price the tradeoff between calls and steps."""

import heapq
from fractions import Fraction
from statistics import mean, median

import batch
import traces


def arm(rows, elapsed, width, paths=None):
    occupied = [0] * width
    mask = work = live = 0
    for i, (actions, _, _) in enumerate(rows):
        t = occupied[0]
        if paths is not None:
            m, s, bits = paths[i]
            work += m[-1]
            live += s[-1]
            mask |= bits << t
        heapq.heapreplace(occupied, t + len(actions))
    steps = sum(len(x[0]) for x in rows)
    ticks = max(occupied)
    return {
        "steps": steps,
        "batches": ticks,
        "calls": ticks if paths is None else mask.bit_count(),
        "rows": steps if paths is None else live,
        "model": work,
        "reward": traces.rounded(x[1] for x in rows),
        "episodes": rows,
        "elapsed": elapsed,
    }


def expected(width, kind):
    return [
        ["".join(map(str, x["actions"])), x["reward"], x["end"]] for x in width[kind]
    ]


def pack(rows):
    # Order matters because the first mode alternates by fit and width.
    return {
        **{k: rows[0][k] for k in ("panel", "task", "seed")},
        "runs": [
            [
                a["width"],
                a["direct"]["elapsed"],
                a["search"]["elapsed"],
                b["direct"]["elapsed"],
                b["search"]["elapsed"],
            ]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ],
        "hash": batch.digest(rows),
    }


def restore(x, r, paths):
    assert (x["panel"], x["task"], x["seed"]) == (r["panel"], r["task"], r["seed"])
    assert sorted(row[0] for row in x["runs"]) == list(range(1, 33))
    rows = []
    for w, *times in x["runs"]:
        for pos in range(2):
            dn, sn = times[2 * pos : 2 * pos + 2]
            assert dn > 0 and sn > 0
            reduced = bool((r["i"] + w + pos) % 2)
            # On this backend, every width above one matches the recorded width 32.
            # The digest covers the entire measured record including each action.
            run = r["explicit" if reduced else "widths"][int(w == 1)]
            data = {k: r[k] for k in traces.META}
            rows.append(
                dict(
                    data,
                    width=w,
                    reduced=reduced,
                    direct=arm(expected(run, "direct"), dn, w),
                    search=arm(expected(run, "search"), sn, w, paths),
                )
            )
    assert batch.digest(rows) == x["hash"]
    return rows


def inspect(rows, r):
    base = expected(r["widths"][1], "direct")
    for position, row in enumerate(rows):
        direct, search = row["direct"], row["search"]
        current = direct["episodes"]
        mismatch = [
            i for i, (a, b) in enumerate(zip(base, current, strict=True)) if a != b
        ]
        assert int(search["reward"] > direct["reward"]) == r["widths"][1]["pick"]
        assert not row["reduced"] or not mismatch
        assert search["episodes"] == expected(r["widths"][1], "search")
        for idx in mismatch:
            a, b = base[idx][0], current[idx][0]
            assert any(u != v for u, v in zip(a, b))
        yield {
            "panel": r["panel"],
            "task": r["task"],
            "seed": r["seed"],
            "width": row["width"],
            "mode": "explicit" if row["reduced"] else "standard",
            "slot": position % 2,
            "pick": int(search["reward"] > direct["reward"]),
            "diff": len(mismatch),
            "different_starts": " ".join(map(str, mismatch)),
            "different_reward": sum(base[i][1] != current[i][1] for i in mismatch),
            "direct_ns": direct["elapsed"],
            "search_ns": search["elapsed"],
            "ns": direct["elapsed"] + search["elapsed"],
            "dcalls": direct["calls"],
            "scalls": search["calls"],
            "dsteps": direct["steps"],
            "ssteps": search["steps"],
            "model": search["model"],
            "leaves": search["rows"],
        }


def fit(rows):
    # Every fit executes the same complete Search at 32 widths.
    assert len(rows) == 32 and len({r["ssteps"] for r in rows}) == 1
    x = [r["scalls"] for r in rows]
    y = [r["search_ns"] for r in rows]
    steps = rows[0]["ssteps"]
    mx, my = mean(x), mean(y)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sum(
        (a - mx) ** 2 for a in x
    )
    residual = (my - slope * mx) / steps
    predicted = [residual * steps + slope * a for a in x]
    r2 = 1 - sum((p - t) ** 2 for p, t in zip(predicted, y, strict=True)) / sum(
        (t - my) ** 2 for t in y
    )
    return slope, residual, r2


def total(data, k):
    return sum(x[k] for x in data)


def compare(data):
    x = [r for r in data if r["mode"] == "standard"]
    y = [r for r in data if r["mode"] == "explicit"]
    assert all(
        (a["seed"], a["width"]) == (b["seed"], b["width"])
        for a, b in zip(x, y, strict=True)
    )
    return {
        "groups": len(x),
        "ordinary_ms": round(total(x, "ns") / 1e6, 3),
        "explicit_ms": round(total(y, "ns") / 1e6, 3),
        "sum_ratio": round(total(y, "ns") / total(x, "ns"), 4),
        "median_ratio": round(
            median(b["ns"] / a["ns"] for a, b in zip(x, y, strict=True)), 4
        ),
        "slower": sum(a["ns"] < b["ns"] for a, b in zip(x, y, strict=True)),
        "diff": [total(v, "diff") for v in (x, y)],
    }


def limit(totals, task, shuffle):
    """Maximum nonnegative price per extra call, measured in Search steps."""
    target = totals[task, shuffle, 32, "admit"]
    limits = []
    for width in range(1, 33):
        fixed = totals[task, shuffle, width, "fixed"]
        saved = fixed["search"] - target["search"]
        extra = target["scalls"] - fixed["scalls"]
        # This holds for the present aggregate panels. It can fail on a single fit.
        assert saved >= 0
        if extra > 0:
            limits.append((Fraction(saved, extra), width))
    return min(limits)


def penalty(cases, prices):
    """Extra serial cost per step at which admission ties the best fixed width."""
    index = {(x["seed"], x["width"], x["rule"]): x for x in cases}

    def estimate(width, rule):
        predicted = steps = 0
        for seed, (call, step, _) in prices.items():
            q = index[seed, width, rule]
            predicted += call * q["scalls"] + step * q["search"]
            steps += q["search"]
        return predicted, steps

    a, s = estimate(32, "admit")
    rivals = []
    limits = []
    for w in range(1, 33):
        b, t = estimate(w, "fixed")
        rivals.append((b, w))
        assert t > s or (t == s and a <= b)
        if t > s:
            limits.append(((a - b) / (t - s), w))
    (b, best), (cost, binding) = min(rivals), max(limits)
    return {
        "best_width": best,
        "admit_vs_best": round(a / b, 4),
        "extra_us": round(max(0, cost) / 1000, 3),
        "binding_width": binding,
    }


def summary(timings, examples, totals):
    for task in traces.TASKS:
        print(task)
        for panel in ("pilot", "c", "d"):
            print(
                panel,
                compare(
                    [r for r in timings if r["task"] == task and r["panel"] == panel]
                ),
            )
        block = [r for r in timings if r["task"] == task and r["panel"] != "pilot"]
        cases = [r for r in examples if r["task"] == task and r["panel"] != "pilot"]
        print("pooled", compare(block))
        changed = {q["seed"] for q in block if q["diff"]}
        print(
            "consistent fits", compare([r for r in block if r["seed"] not in changed])
        )
        for slot in (0, 1):
            print(
                "ordinary slot",
                slot,
                compare(
                    [
                        r
                        for r in block
                        if (r["slot"] == slot) == (r["mode"] == "standard")
                    ]
                ),
            )
        print("step threshold", limit(totals, task, 0))
        spread = [float(limit(totals, task, j)[0]) for j in range(1, 33)]
        print("shuffle range", min(spread), median(spread), max(spread))
        for mode in ("standard", "explicit"):
            estimates = {
                s: fit([r for r in block if r["seed"] == s and r["mode"] == mode])
                for s in sorted({r["seed"] for r in block})
            }
            assert all(a > 0 and b > 0 for a, b, _ in estimates.values())
            print(
                mode,
                "median call us, step us, ratio, minimum R2",
                [
                    round(x, 4)
                    for x in (
                        median(a for a, _, _ in estimates.values()) / 1000,
                        median(b for _, b, _ in estimates.values()) / 1000,
                        median(a / b for a, b, _ in estimates.values()),
                        min(c for _, _, c in estimates.values()),
                    )
                ],
            )
            print("serial cost", penalty(cases, estimates))


def crosscheck(rows, prefix, times):
    """Compare against the earlier ordinary wide timers on the same frozen fits."""
    ordinary = [x for x in rows if x["mode"] == "standard"]
    a, b, _ = fit(ordinary)
    full = next(x for x in ordinary if x["width"] == 32)
    predicted = (a * prefix["scalls"] + b * prefix["search"]) / (
        a * full["scalls"] + b * full["ssteps"]
    )
    steps = prefix["search"] / full["ssteps"]
    _, full_ns, early_ns = times
    ratio = early_ns / full_ns
    return steps < 1, 100 * abs(predicted - ratio), 100 * abs(steps - ratio)


def errors(checks):
    for saved in (True, False):
        pairs = [(x, y) for early, x, y in checks if saved == early]
        print(
            "early",
            saved,
            len(pairs),
            "closer",
            sum(x < y for x, y in pairs),
            "median and max error in percentage points for call model and steps",
            [(round(median(q), 3), round(max(q), 3)) for q in zip(*pairs, strict=True)],
        )
