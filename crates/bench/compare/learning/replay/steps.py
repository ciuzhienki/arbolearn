"""Paired depth-one interventions and terminal diagnoses."""

import csv
from collections import Counter
from statistics import mean

from fits import paired
from records import ARMS as TASKS
from records import MODES, arm


def metrics(row, mode):
    idx = arm(row, mode)
    cols = list(zip(*(arms[idx] for _, arms in row["trials"]), strict=True))
    rew, good, acts, edges, leaves, changes, term = cols
    validate = mode == "chosen"
    deploy_full = idx == 2
    return {
        "reward": mean(rew),
        "success": sum(good),
        "env": sum(acts),
        "diagnostic_edges": sum(edges),
        "diagnostic_leaves": sum(leaves),
        "disagree": sum(changes),
        "switch_terminal": sum(term),
        "policy_edges": sum(edges) if idx in (1, 2) else 0,
        "policy_infer": sum(leaves)
        if deploy_full
        else sum(acts) + (sum(leaves) if idx == 1 else 0),
        "val_env": sum(v[1] for v in row["valid"]) if validate else 0,
        "val_edges": row["charge"][0] if validate else 0,
        "val_infer": row["charge"][1] + row["valid"][0][1] if validate else 0,
    }


def task(rows):
    records = {}
    scores = {mode: [metrics(row, mode) for row in rows] for mode in MODES}
    for mode in MODES:
        stat = {key: mean(m[key] for m in scores[mode]) for key in scores[mode][0]}
        for before in ["direct", "once", "full"]:
            stat["vs_" + before] = paired(
                [
                    a["reward"] - b["reward"]
                    for a, b in zip(scores[mode], scores[before], strict=True)
                ]
            )
        changes = [
            (arms[0][1], arms[arm(r, mode)][1]) for r in rows for _, arms in r["trials"]
        ]
        stat["lost"] = changes.count((True, False))
        stat["recover"] = changes.count((False, True))
        records[mode] = stat
    first = [
        (event, arms) for r in rows for event, arms in r["trials"] if event is not None
    ]
    promised = [event[4] for event, _ in first]
    actual = [arms[1][0] - arms[0][0] for _, arms in first]
    direct_fail = [arms for r in rows for _, arms in r["trials"] if not arms[0][1]]
    decisions = {
        "changed": len(first),
        "chose_full": sum(r["pick"] for r in rows),
        "direct_failures": len(direct_fail),
    }
    if first:
        decisions.update(
            q_margin=mean(x[3] for x, _ in first),
            backup_margin=mean(promised),
            actual_reward=mean(actual),
            better=sum(x > 0 for x in actual),
            same=actual.count(0),
            worse=sum(x < 0 for x in actual),
        )
    for tag, bucket in [
        ("terminal_override", [arms for arms in direct_fail if arms[3][6]]),
        ("other_failures", [arms for arms in direct_fail if not arms[3][6]]),
    ]:
        decisions[tag] = {
            "n": len(bucket),
            "once": sum(b[1][1] for b in bucket),
            "full": sum(b[2][1] for b in bucket),
        }
    records["decisions"] = decisions
    return records


def costs(rows):
    total = Counter()
    for r in rows:
        total.update(
            collection=4096,
            updates=1024,
            draws=65536,
            validation=sum(v[1] for v in r["valid"]),
            validation_edges=r["charge"][0],
            validation_neural=r["charge"][1] + r["valid"][0][1],
        )
        if "scalar_audit" in r:
            total.update(audit_fits=1, drifted_starts=len(r["scalar_audit"]))
        for _, arms in r["trials"]:
            for a in arms:
                if "scalar_audit" in r:
                    total.update(
                        audit_steps=a[2],
                        audit_edges=a[3],
                        audit_roots=a[2],
                        audit_leaves=a[4],
                    )
                total.update(
                    test=a[2], test_edges=a[3], test_roots=a[2], test_leaves=a[4]
                )
    return dict(total)


def solve(rows):
    result = {name: task([r for r in rows if r["task"] == name]) for name in TASKS}
    result["actual"] = costs(rows)
    return result


def failures(data, fp):

    w = csv.writer(fp, lineterminator="\n")
    w.writerow(
        [
            "task",
            "panel",
            "seed",
            "test",
            "start",
            "method",
            "reference",
            "reward_change",
            "lost_success",
        ]
    )
    for row in data:
        for i, (_, arms) in enumerate(row["trials"]):
            for method, base in [
                ("once", "direct"),
                ("full", "direct"),
                ("full", "once"),
                ("chosen", "direct"),
                ("chosen", "full"),
            ]:
                a = arms[arm(row, method)]
                b = arms[arm(row, base)]
                loss = b[1] and not a[1]
                if loss or a[0] < b[0]:
                    w.writerow(
                        [row[k] for k in ("task", "panel", "seed", "test")]
                        + [i, method, base, a[0] - b[0], int(loss)]
                    )


def causal(row, boundaries):
    # CartPole pays one per step. Lengths give the discounted gap at a shared prefix.
    gamma = 0.95
    trials = row["trials"]
    live = [(e, a) for e, a in trials if e is not None and not (e[5] or e[6])]
    assert all(e is None or e[5] == e[6] for e, _ in trials)
    total = [mean(a[k][2] for _, a in trials) for k in range(3)]
    out = {
        "test": row["test"],
        "seed": row["seed"],
        "steps": total,
        "first": total[1] - total[0],
        "later": total[2] - total[1],
        "full_changes": mean(a[2][5] for _, a in trials),
        "endings": boundaries[row["seed"]][:3],
        "validation": row["valid"],
        "pick": row["pick"],
        "live": len(live),
    }
    if not live:
        return out
    actual = [
        (gamma ** (a[0][2] - e[0]) - gamma ** (a[1][2] - e[0])) / (1 - gamma)
        for e, a in live
    ]
    end = max(e[0] for e, _ in live)
    out.update(
        latest=end,
        q_advantage=mean(e[3] for e, _ in live),
        proposed=mean(e[4] for e, _ in live),
        discounted_gain=mean(actual),
        cutoff_bound=gamma ** (500 - end) / (1 - gamma),
        better=sum(x > 0 for x in actual),
        tie=actual.count(0),
        worse=sum(x < 0 for x in actual),
    )
    return out
