"""Select cutoffs without transfer observations and price each deployment."""

from collections import Counter
from statistics import fmean

from bridge import BANDS, FIXED, ORDER, SELECT, THRESHOLDS, require, table

# The tuning order makes a tie favor Guard, then Length.
CHAMPIONS = ("Fixed", "Length", "Primitive", "Interrupt", "Suffix", "Force")
GRID = tuple(range(7))
SPLITS = ("96", "Two", "144", "192")
USE = "panel group band tasks total_launches empty small quota_empty quota_small quota stop matched count rotate"
STOP = "panel group pools k0 k1 k2 k3 mean_k quota_calls stop_calls save"


def extend(task, mask, index, t):
    return task.guard((mask >> index) & 1, t)


def score(pool, k, t):
    if k == "Length":
        return fmean(x.views[2][f"L{t}"][0] for x in pool.tasks)
    if k in FIXED:
        return fmean(x.views[2][k][0] for x in pool.tasks)
    if k in ("Early", "Fixed"):
        return fmean(x.guard(0 if k == "Early" else 2, t)[0] for x in pool.tasks)
    mask = pool.plans[t][0 if k == "Quota" else 2]
    return fmean(extend(x, mask, j, t)[0] for j, x in enumerate(pool.tasks))


def choose(data):
    result = {}
    scores = {}
    rows = [
        [
            "method",
            "value",
            "development",
            "shortlist",
            "validation",
            "chosen",
            "champion",
        ]
    ]
    for k in (*ORDER, *FIXED):
        params = GRID if k == "Length" else (0,) if k in FIXED else THRESHOLDS
        for t in params:
            scores[k, t] = tuple(
                fmean(score(p, k, t) for p in data[name, "main"]) for name in SELECT
            )
        short = sorted(params, key=lambda t: -scores[k, t][0])[:3]
        win = min(short, key=lambda t: (-scores[k, t][1], t))
        result[k] = win
        for t in params:
            a, b = scores[k, t]
            rows.append([k, t, a, int(t in short), b, int(t == win)])
    best = max(CHAMPIONS, key=lambda k: scores[k, result[k]][1])
    result["Champion"] = best
    for row in rows[1:]:
        row.append(int(bool(row[-1]) and row[0] == best))
    return result, table(rows)


def masks(pool, choice):
    q, s, r, m = pool.plans[choice["Quota"]]
    few = sorted(range(6), key=lambda j: pool.tasks[j].counts[0][1])[:3]
    return {
        "Quota": q,
        "Stop": s,
        "Rotation": r,
        "Turn": r,
        "Matched": m,
        "Count": sum(1 << i for i in few),
    }


def variants(pool, choice):
    offers = masks(pool, choice)
    threshold = choice["Quota"]
    for j, x in enumerate(pool.tasks):
        a = {k: x.views[2][k] for k in FIXED}
        a["Length"] = x.views[2][f"L{choice['Length']}"]
        a["Fixed"] = x.guard(2, choice["Fixed"])
        a["Early"] = x.guard(0, choice["Early"])
        a["First"] = x.guard(0, threshold)
        a["Same144"] = x.guard(2, threshold)
        a["Champion"] = a[choice["Champion"]]
        expense = dict.fromkeys(a, 3024)
        expense["Early"] = expense["First"] = 2160
        for k, mask in offers.items():
            cutoff = choice["Rotation"] if k == "Rotation" else threshold
            a[k] = extend(x, mask, j, cutoff)
            expense[k] = 2160 + 1728 * ((mask >> j) & 1)
        for slot, name in enumerate(SPLITS):
            for t in (4, 8):
                key = f"G{name}_{t}"
                a[key] = x.guard(slot, t)
                expense[key] = (2160, 3888, 3024, 3888)[slot]
        yield x, a, expense


def usage(data, choice):
    summary = []
    details = []
    for (panel, group), pools in data.items():
        totals = Counter()
        events = {}
        for pool in pools:
            offers = masks(pool, choice)
            k = offers["Stop"].bit_count()
            require(offers["Matched"].bit_count() == k, "equal call count")
            require(
                offers["Quota"].bit_count() == offers["Turn"].bit_count() == 3, "quota"
            )
            totals[k] += 1
            for j, x in enumerate(pool.tasks):
                n = x.counts[0][1]
                q = (offers["Quota"] >> j) & 1
                row = events.setdefault(x.band, [0] * 11)
                for i, v in enumerate(
                    (
                        1,
                        n,
                        n == 0,
                        0 < n <= 15,
                        q * (n == 0),
                        q * (0 < n <= 15),
                        *(
                            (offers[k] >> j) & 1
                            for k in ("Quota", "Stop", "Matched", "Count", "Turn")
                        ),
                    )
                ):
                    row[i] += v
        n = len(pools)
        k = fmean(totals.elements())
        charges = 12960 + 1728 * k
        summary.append(
            [
                panel,
                group,
                n,
                *(totals[j] for j in range(4)),
                k,
                18144,
                charges,
                1 - charges / 18144,
            ]
        )
        details.extend((panel, group, BANDS[b], *v) for b, v in sorted(events.items()))
    return summary, details
