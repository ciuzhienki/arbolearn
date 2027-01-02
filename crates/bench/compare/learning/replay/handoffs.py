"""Reconstruct the effect of delaying each return to direct CartPole control."""

import json
import math
from statistics import mean, median

from records import ROOT


def audit(row, log):
    assert row["seed"] == log["seed"] and row["test"] == log["test"]
    changes = 0
    suffix = 0
    critical = []
    beneficial = neutral = harmful = 0
    for (first, arms), (chain, event) in zip(row["trials"], log["trials"], strict=True):
        direct, once, full, _ = arms
        assert len(chain) == full[5]
        if chain:
            assert first[0] == chain[0][0]
        else:
            assert first is None
        for k, reference in enumerate((direct, once)):
            expected = (reference[2], reference[1])
            assert (
                (chain[k][1], chain[k][2]) if k < len(chain) else (full[2], full[1])
            ) == expected
        last = -1
        gains = []
        for index, (t, h, ok) in enumerate(chain):
            assert last < t < full[2] and t < h <= 500
            assert ok in (0, 1) and (not ok or h == 500)
            last = t
            later = chain[index + 1][1] if index + 1 < len(chain) else full[2]
            gains.append(later - h)
            suffix += h - t
            changes += 1
            beneficial += int(later > h)
            neutral += int(later == h)
            harmful += int(later < h)
        assert sum(gains) == full[2] - direct[2]
        assert bool(event) == (direct[1] and not full[1])
        if not event:
            continue
        i, a, b, q, backup, angle, u, v = event
        assert {a, b} == {0, 1} and abs(angle) <= math.radians(12)
        assert all(map(math.isfinite, event)) and q >= 0 and backup >= 0
        assert i == max(k for k, (_, _, ok) in enumerate(chain) if ok)
        t = chain[i][0]
        # One more proposed action moves the handoff to the next disagreement.
        after = gains[i] + 500
        assert t < after <= 500
        critical.append(
            {
                "time": t,
                "step_loss": 500 - after,
                "inflection": i,
                "q_margin": q,
                "backup": backup,
                "real": (0.95 ** (500 - t) - 0.95 ** (after - t)) / 0.05,
                "worse_tilt": abs(v) > abs(u),
                "angle_difference": abs(v) - abs(u),
                "earlier_loss": any(not previous[2] for previous in chain[:i]),
            }
        )
    n = sum(arms[2][2] for _, arms in row["trials"])
    assert n == log["replayed"] and log["edges"] == 4 * n
    assert 0 <= log["leaves"] <= log["edges"]
    assert log["angles"] == 4 * len(critical) and suffix == log["suffix"]
    assert beneficial + neutral + harmful == changes
    return {
        "fit": row["seed"],
        "critical": len(critical),
        "changes": changes,
        "better": beneficial,
        "same": neutral,
        "worse": harmful,
        "time_median": median(x["time"] for x in critical),
        "prior_failure": sum(x["earlier_loss"] for x in critical),
        "strict_at_boundary": sum(
            min(x["backup"], x["q_margin"]) > 0 for x in critical
        ),
        "first_only": sum(x["inflection"] == 0 for x in critical),
        "worse_tilt": sum(x["worse_tilt"] for x in critical),
        **{
            key: mean(x[key] for x in critical)
            for key in (
                "time",
                "step_loss",
                "q_margin",
                "backup",
                "real",
                "angle_difference",
            )
        },
        "work": {
            "real": n,
            "model": log["edges"] + log["angles"] + suffix,
            "neural": log["leaves"] + n + suffix,
            "suffix": suffix,
        },
    }


def compare(rows):
    logs = [json.loads(s) for s in (ROOT / "handoffs.jsonl").read_text().splitlines()]
    affected = (
        r
        for r in rows
        if r["task"] == "cartpole"
        and any(a[0][1] and not a[2][1] for _, a in r["trials"])
    )
    return [audit(row, log) for row, log in zip(affected, logs, strict=True)]
