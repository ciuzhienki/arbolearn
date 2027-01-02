"""Preserve the physical row ledger and form within-position wall ratios."""

from statistics import fmean, median

from calibrate import GRID, choices
from outcomes import PHASES, slices
from plans import ARMS, GAMES
from positions import expect


def tail(values):
    """Nearest-rank 95th percentile."""
    return sorted(values)[(95 * len(values) - 1) // 100]


def scalar(record, waves):
    jobs = record["jobs"]
    a, b, c, d, e = record["times"]
    encoded = sum(w["prepare_ns"] for w in waves)
    response = sum(w["response_ns"] for w in waves)
    fixed = c - b + e - d
    other = (e - a) - (response + encoded + fixed)
    expect(other >= 0, "overlapping clocks")
    return {
        "phase": record["phase"],
        "position": tuple(t["game"] for t in jobs),
        "jobs": jobs,
        "arm": record["arm"],
        "requested": sum(w["count"] for w in waves),
        "up": sum(w["encoded"] for w in waves),
        "down": sum(w["received"] for w in waves),
        "prepare": encoded,
        "reply": response,
        "plan": c - b,
        "sample": e - d,
        "root": b - a,
        "children": d - c,
        "other": other,
        "wall": e - a,
    }


def report(key, entries):
    def total(k):
        return sum(e[k] for e in entries)

    n = key["width"] * key["calls"]
    elapsed = total("wall") / 1e9
    req = total("requested")
    times = [e["wall"] / 1e6 for e in entries]
    timers = ("prepare", "reply", "plan", "sample", "other", "root", "children")
    return {
        **key,
        "roots": n,
        "scored": req - n,
        "max_batch": max(e["requested"] - key["width"] for e in entries),
        "tickets": sum(t["tickets"] for e in entries for t in e["jobs"]),
        "requests": req,
        "neural_rows": req * 2,
        "send_B": total("up"),
        "get_B": total("down"),
        "elapsed_s": elapsed,
        "median_ms": median(times),
        "p95_ms": tail(times),
        "max_ms": max(times),
        "roots_s": n / elapsed,
        "neural_rows_s": 2 * req / elapsed,
        "scores_s": (req - n) / elapsed,
        **{x + "_ms": total(x) / 1e6 / len(entries) for x in timers},
    }


def ratios(key, entries, ref):
    req = [e["requested"] / q["requested"] for e, q in zip(entries, ref, strict=True)]
    width = key["width"]
    costs = [
        (e["requested"] - width) / (q["requested"] - width)
        for e, q in zip(entries, ref, strict=True)
    ]
    result = {**key, "request_ratio": fmean(req), "successor_ratio": fmean(costs)}
    for column in ("wall", "reply"):
        rr = [e[column] / q[column] for e, q in zip(entries, ref, strict=True)]
        result.update(
            {
                column + "_median": median(rr),
                column + "_p95": tail(rr),
                column + "_max": max(rr),
                column + "_faster": sum(x < 1 for x in rr),
                column + "_ratio": sum(e[column] for e in entries)
                / sum(q[column] for q in ref),
            }
        )
    return result


def drift(key, entries):
    jobs = [t for e in entries for t in e["jobs"]]
    totals = ("root_changed", "changed_scores", "set_changed", "changes")
    peaks = ("prior_error", "white_error", "score_error")
    return {
        **key,
        "roots": len(jobs),
        "comparisons": sum(len(t["ids"]) for t in jobs),
        **{name: sum(t[name] for t in jobs) for name in totals},
        **{name: max(t[name] for t in jobs) for name in peaks},
    }


def sequence(records):
    groups = {}
    for row in records:
        if len(row["jobs"]) == 1:
            key = row["phase"], row["position"][0]
            groups.setdefault(key, {})[row["arm"]] = row
    shown = []
    for (phase, game), current in groups.items():
        order = tuple(current)
        left = current["tickets"]
        right = current["dense"]
        shown.append(
            {
                "phase": PHASES[phase],
                "game": game,
                "order": "".join(x[0].upper() for x in current),
                "tickets_first": int(order.index("tickets") < order.index("dense")),
                "wall_ratio": left["wall"] / right["wall"],
                "reply_ratio": left["reply"] / right["reply"],
            }
        )
    summaries = []
    for phase in (*PHASES, "all"):
        for before in [0, 1]:
            cells = [
                r
                for r in shown
                if r["tickets_first"] == before and phase in ("all", r["phase"])
            ]
            expect(len(cells) == (24 if phase == "all" else 8), "imbalanced order")
            summaries.append(
                {
                    "phase": phase,
                    "tickets_first": before,
                    "roots": len(cells),
                    "wall_median": median(c["wall_ratio"] for c in cells),
                    "reply_median": median(c["reply_ratio"] for c in cells),
                }
            )
    return {"ratios": shown, "order": summaries}


def delivery(calls, meta):
    waves = meta["waves"][-2 * len(calls) :]
    records = [scalar(c, waves[2 * i : 2 * i + 2]) for i, c in enumerate(calls)]
    service = []
    checks = []
    pairs = []
    for width in [1, GAMES]:
        for phase, subset in slices([r for r in records if len(r["jobs"]) == width]):
            lookup = {(r["phase"], r["position"], r["arm"]): r for r in subset}
            expect(len(lookup) == len(subset), "unexpected replicate")
            for arm in ARMS:
                rows = [e for e in subset if e["arm"] == arm]
                key = {"width": width, "phase": phase, "arm": arm, "calls": len(rows)}
                service.append(report(key, rows))
                checks.append(drift(key, rows))
                opponents = ["dense", "prefix"] if arm == "tickets" else ["dense"]
                for base in opponents:
                    if base != arm:
                        ctrl = [lookup[r["phase"], r["position"], base] for r in rows]
                        pairs.append(ratios({**key, "ref": base}, rows, ctrl))

    different = any(
        r[c]
        for r in checks
        for c in ("root_changed", "changed_scores", "set_changed", "changes")
    )
    passed = sum(
        r["wall_median"] <= 0.75 and r["wall_p95"] <= 1
        for r in pairs
        if r["arm"] == "tickets"
        and r["ref"] == "dense"
        and r["phase"] in PHASES
        and r["width"] == 1
    )
    decision = {
        "agreement": int(not different),
        "wall_phases": passed,
        "service_gate": int(not different and passed >= 2),
    }
    return {
        **sequence(records),
        "service": service,
        "drift": checks,
        "pairs": pairs,
    }, decision


def session(meta, count, device):
    waves = meta["waves"]
    profile = meta["profile"]
    scores = choices(profile["samples"])
    candidates = []
    for threads, batch in GRID:
        selected = [
            item for item in profile["samples"] if item["point"] == [threads, batch]
        ]
        physical = sum(item["rows"] for item in selected)
        batches = sum(item["batches"] for item in selected)
        candidates.append(
            {
                "threads": threads,
                "cap": batch,
                "neural_rows": physical,
                "batches": batches,
                "mean_batch": physical / batches,
                "first_s": sum(selected[0]["times"][1:]) / 1e9,
                "second_s": sum(selected[1]["times"][1:]) / 1e9,
                "mean_s": scores[threads, batch] / 1e9,
            }
        )
    rows = meta["network"]["rows"]
    batches = meta["network"]["batches"]
    service = waves[-2 * 3 * (1 + GAMES) * len(PHASES) :]
    lead = waves[:2]
    pre = sum(w["count"] for w in lead)
    scored = sum(w["count"] for w in service)
    seconds = (meta["end"] - meta["start"]) / 1e9
    summary = {
        "gpu": profile["gpu"],
        "threads": profile["chosen"][0],
        "cap": profile["chosen"][1],
        "waves": len(waves),
        "controls": pre,
        "generate": count - scored - pre,
        "service": scored,
        "requests": count,
        "neural_rows": rows,
        "batches": batches,
        "mean_batch": rows / batches,
        "seconds": seconds,
        "launch_s": meta["launch_ns"] / 1e9,
        "lead_s": sum(w["response_ns"] + w["prepare_ns"] for w in lead) / 1e9,
        "generate_s": meta["generation_ns"] / 1e9,
        "service_s": meta["service_ns"] / 1e9,
        "engine_cpu_s": sum(meta["engine_cpu"]),
        "python_cpu_s": sum(meta["parent"][:2]),
        "python_kib": meta["parent"][2],
        "child_kib": meta["children"][2],
        "sensor_exit": int(meta["sensor_early_exit"]),
        **device,
    }
    return {"session": [summary], "calibration": candidates}
