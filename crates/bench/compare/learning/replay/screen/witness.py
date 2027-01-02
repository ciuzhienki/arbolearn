"""Reconstruct the first shape-dependent greedy change without f32 rounding errors."""

from fractions import Fraction as F

from traces import ARMS, MODES, flatten


def affine(x, n, parameters):
    y = [F(0)] * n
    for a in x:
        y = [v + a * next(parameters) for v in y]
    return [v + next(parameters) for v in y]


def exact(case):
    i, h, n = case["shape"]
    assert len(case["state"]) == i
    p = iter(map(F, case["parameters"]))
    hidden = [max(F(0), z) for z in affine(map(F, case["state"]), h, p)]
    output = affine(hidden, n, p)
    assert next(p, None) is None
    return [output[j] for j in case["actions"]]


def changes(r):
    trials = dict(zip(MODES, flatten(r), strict=True))
    for before, after in [
        ("wide", "single"),
        ("explicit-wide", "explicit-single"),
        ("single", "explicit-single"),
        ("single", "explicit-wide"),
    ]:
        for arm in ARMS:
            for i, (a, b) in enumerate(
                zip(trials[before][arm], trials[after][arm], strict=True)
            ):
                if a == b:
                    continue
                assert a["initial"] == b["initial"]
                time = next(
                    t
                    for t, (x, y) in enumerate(zip(a["actions"], b["actions"]))
                    if x != y
                )
                yield {
                    "panel": r["panel"],
                    "task": r["task"],
                    "seed": r["seed"],
                    "from": before,
                    "to": after,
                    "arm": arm,
                    "id": i,
                    "time": time,
                    "a": a["actions"][time],
                    "b": b["actions"][time],
                    **{
                        f"{side}_{k}": row[k]
                        for side, row in [("a", a), ("b", b)]
                        for k in ("reward", "steps", "success", "edges", "leaves")
                    },
                }


def sweep(data, width, slot):
    """Find a slot in each run of identical adjacent predictions."""
    assert len(data) == 32
    for n, runs in enumerate(data, 1):
        starts = [i for i, _ in runs]
        assert starts == sorted(set(starts)) and starts[0] == 0 and starts[-1] < n
        assert all(q for _, q in runs)
    return next(q for i, q in reversed(data[width - 1]) if i <= slot)


def probes(r, changes):
    paths = r["widths"][0]["direct"]
    first = [c for c in changes if c["from"] == "wide" and c["arm"] == "direct"]
    for c, p in zip(first, r["probes"], strict=True):
        i, t = c["id"], c["time"]
        live = [j for j, x in enumerate(paths) if x["steps"] > t]
        width, slot = len(live), live.index(i)
        assert [p[k] for k in ("id", "time", "width", "slot")] == [i, t, width, slot]
        a, b = (p["actions"].index(c[k]) for k in ("a", "b"))
        for key, act, prob in zip(
            ("scores", "single"), (a, b), p["probabilities"], strict=True
        ):
            q = p[key]
            assert (
                len(q) == len(p["actions"])
                and q[act] == max(q)
                and prob == 1 / q.count(max(q))
            )
        wide, single = p["scores"], p["single"]
        assert (
            sweep(p["sweep"], width, slot) == wide and sweep(p["sweep"], 1, 0) == single
        )
        reduced = sweep(p["reduced"], 1, 0)
        ref = exact(p)
        yield {k: c[k] for k in ("panel", "task", "seed", "id", "time", "a", "b")} | {
            "width": width,
            "slot": slot,
            "exact_gap": float(ref[a] - ref[b]),
            "batch_gap": wide[a] - wide[b],
            "single_gap": single[a] - single[b],
            "reduced_gap": reduced[a] - reduced[b],
            "stable_multi": all(run == [[0, wide]] for run in p["sweep"][1:]),
            "all_reduced_single": all(run == [[0, single]] for run in p["reduced"]),
        }
