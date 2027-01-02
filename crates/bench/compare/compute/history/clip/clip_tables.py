"""Describe paired root returns and count clipping effects in each block."""

import collections
import math
import statistics as st

from collect import ARMS, DEV, EPS, GRADE, ORACLE, STOPS, actions, arm, policy


def table(header, rows):
    def token(v):
        return f"{v:.10f}" if isinstance(v, float) else str(v)

    return (
        "\t".join(header.split())
        + "\n"
        + "".join("\t".join(map(token, row)) + "\n" for row in rows)
    )


def estimate(values, multiplicity=1):
    n = len(values)
    m = st.fmean(values)
    se = st.stdev(values) / math.sqrt(n)
    z = st.NormalDist().inv_cdf(1 - 0.025 / multiplicity)
    return m, se, m - z * se, m + z * se


def metrics(a, j):
    scores = a["windows"][j]["scores"]
    p = policy(scores)
    acts = actions(scores)
    best = [-0.04 + 0.95 * max(0.08, 0.39 * x) > 0.18 for x in GRADE] + [
        0.39 * x > 0.08 for x in GRADE
    ]
    return (
        st.fmean(p),
        min(p),
        st.fmean(x == y for x, y in zip(acts, best, strict=True)),
    )


def paired(scope, step, x, y, a, b, goal):
    def difference(u, v):
        return u - v if abs(u - v) > EPS else 0.0

    diffs = [difference(u, v) for u, v in zip(a, b, strict=True)]
    result = estimate(diffs, 8 if x == "C" else 1)
    m, se = result[:2]
    mid = len(diffs) // 2
    halves = (st.fmean(diffs[:mid]), st.fmean(diffs[mid:]))
    losses = sum(v <= -0.02 for v in diffs)
    wins = sum(v >= 0.02 for v in diffs)
    passed = (
        int(m > goal + se and min(halves) > goal and losses <= 1)
        if goal is not None
        else "-"
    )
    return (
        scope,
        step,
        x,
        y,
        len(diffs),
        *result,
        *halves,
        min(diffs),
        losses,
        wins,
        sum(v != 0 for v in diffs),
        goal if goal is not None else "-",
        passed,
    )


def mechanism_rows(errors):
    for k in (*STOPS, "total"):
        for kind in ("root_seen", "root_missing", "continue", "all"):
            for ref in ("opt", "chosen"):
                agg = collections.Counter()
                for (block, group, method), counts in errors.items():
                    if (
                        (k == "total" or k == block)
                        and (kind == "all" or group == kind)
                        and ref == method
                    ):
                        agg.update(counts)
                if agg["live"]:
                    yield (
                        k,
                        kind,
                        ref,
                        *(
                            agg[key]
                            for key in (
                                "live",
                                "changed",
                                "outside",
                                "help",
                                "equal",
                                "harm",
                                "pre_abs",
                                "post_abs",
                                "removed",
                                "added",
                            )
                        ),
                    )


def report(dev, screen, times, selection, gate, events, errors):
    rows, policy_rows, cost, traffic = [], [], [], []
    passed = 0
    h = selection["period"]
    for part, sample, arms in (
        ("dev", dev, DEV),
        ("screen", screen, ARMS),
        ("suffix", screen[16:], ARMS),
    ):
        if not sample:
            continue
        for j, k in enumerate(STOPS):
            values = {}
            for key in arms:
                obs = [arm(r, key) for r in sample]
                results = list(zip(*(metrics(a, j) for a in obs), strict=True))
                values[key] = results[0]
                stats = estimate(results[0])
                policy_rows.append(
                    (
                        part,
                        k,
                        key,
                        len(obs),
                        *stats,
                        ORACLE - stats[0],
                        min(results[0]),
                        st.fmean(results[1]),
                        st.fmean(results[2]),
                    )
                )
                if part == "suffix":
                    continue
                # All histories have the same checked counts at each stop.
                a = obs[0]
                w = a["windows"][j]
                live = k - (h if key in ("C", "W", "S") else 0)
                probe = 2 * live if key == "C" else 0
                root = k if key in ("C", "W") else 0
                traffic.append(
                    (
                        part,
                        k,
                        key,
                        a["h"],
                        w["copies"],
                        k,
                        live,
                        live,
                        72 * k,
                        48 * live,
                        w["reads"],
                        w["writes"],
                        72 * w["reads"],
                        72 * w["writes"],
                        root,
                        probe,
                        16 * root + 24 * probe,
                        32,
                    )
                )
                clocks = [arm(t, key)["windows"][j] for t in times[part]]
                cost.append(
                    (
                        part,
                        k,
                        key,
                        len(clocks),
                        *(
                            st.median(t[f] for t in clocks)
                            for f in ("setup", "train", "diagnostic", "inference")
                        ),
                    )
                )
            if part == "dev":
                continue
            for control, goal in (
                ("W", selection["margin"]),
                ("N", selection["margin"]),
                ("S", -0.0005),
                ("D", None),
            ):
                row = paired(part, k, "C", control, values["C"], values[control], goal)
                rows.append(row)
                if part == "screen" and goal is not None:
                    passed += row[-1]
            rows.append(paired(part, k, "W", "N", values["W"], values["N"], None))
    first = []
    for index, name in enumerate(("label", "loss", "root_action")):
        data = [e[index] for e in events]
        seen = [x for x in data if x]
        first.append(
            (
                name,
                len(data),
                len(seen),
                len(data) - len(seen),
                min(seen, default=0),
                st.median(seen) if seen else 0,
                max(seen, default=0),
            )
        )
    g = gate or {"active": 0, "changed": 0, "live": 0}
    summary = (
        len(dev),
        h,
        ORACLE,
        selection["gap"],
        selection["margin"],
        g["active"],
        g["changed"],
        g["live"],
        len(screen),
        passed,
        int(len(screen) == 48 and passed == 6),
    )
    return {
        "summary.tsv": table(
            "dev H oracle gap margin active16 changed16 live16 n passed continue",
            [summary],
        ),
        "policies.tsv": table(
            "part step arm n mean se low high gap worst mean_min_grade_value action_agreement",
            policy_rows,
        ),
        "pairs.tsv": table(
            "part step left right n mean se low high first_half second_half worst severe_loss severe_gain nonzero margin pass",
            rows,
        ),
        "mechanism.tsv": table(
            "block kind reference live changed outside helped tied harmed abs_before abs_after removed added",
            mechanism_rows(errors),
        ),
        "first.tsv": table("event n seen absent min median max", first),
        "traffic.tsv": table(
            "part step arm H copies current_calls online_next_calls frozen_next_calls current_rows successor_rows label_reads label_writes read_f32 write_f32 audit_root_calls audit_next_calls audit_rows stop_policy_rows",
            traffic,
        ),
        "costs.tsv": table(
            "part step arm n median_setup_ns median_train_ns median_diagnostic_ns median_stop_inference_ns",
            cost,
        ),
    }
