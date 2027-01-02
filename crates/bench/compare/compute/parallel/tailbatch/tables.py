"""Report work and timing separately. Never pool raw callback timings as trials."""

from collections import Counter, defaultdict
from fractions import Fraction
from statistics import median

import audit
import schedule as s
from schedule import d

CLOCKS = ("arrival", "first", "warm", "closed", "process")
COUNTS = (
    "expanded",
    "terminals",
    "neural_rows",
    "skip",
    "direct",
    "eager",
    "capture",
    "replay",
    "splits",
    "live_splits",
    "tail_ones",
    "other_ones",
    "full",
    "both_replayed",
    "eligible_ns",
    "first_direct_shapes",
    "first_direct_ns",
    "eager_ns",
    "capture_ns",
    "model_ns",
)
PAIRS = ("GU", "SD", "SU", "SG", "DU")
PHASES = ("cold", "warm")


def screen(pairs):
    d.check(len(pairs) == 4, "need all four blocks")
    a, b = map(sum, zip(*pairs, strict=True))
    ratios = [Fraction(x, y) for x, y in pairs]
    omitted = max(Fraction(a - x, b - y) for x, y in pairs)
    passed = (
        10 * a <= 9 * b
        and median(ratios) <= Fraction(9, 10)
        and max(ratios) < 1
        and omitted <= Fraction(19, 20)
    )
    return {
        "ab_ba": sum(x for x, _ in pairs[:2]) / sum(y for _, y in pairs[:2]),
        "cd_dc": sum(x for x, _ in pairs[2:]) / sum(y for _, y in pairs[2:]),
        "candidate_ns": a,
        "baseline_ns": b,
        "total": a / b,
        "median": float(median(ratios)),
        "worst": float(max(ratios)),
        "worst_omitted": float(omitted),
        "slower": sum(x > 1 for x in ratios),
        "speed": int(passed),
    }


def compare(pairs):
    counts = Counter()
    for a, b in pairs:
        counts["score_runs"] += a["digest"] != b["digest"]
        for k, n in audit.WIDTHS.items():
            x, y = a["result"][k], b["result"][k]
            counts[k] += sum(x[j : j + n] != y[j : j + n] for j in range(0, len(x), n))
            if k in audit.REAL:
                diff = max(
                    abs(v - w)
                    for v, w in zip(audit.floats(x), audit.floats(y), strict=True)
                )
                counts[k + "_max"] = max(diff, counts[k + "_max"])
        counts["traces"] += sum(
            x != y for x, y in zip(a["events"], b["events"], strict=True)
        )
        for x, y in zip(a["loss"], b["loss"], strict=True):
            counts["better"] += x < y
            counts["worse"] += x > y
    counts["same_labels"] = int(not any(counts[k] for k in (*audit.WIDTHS, "traces")))
    return dict(counts)


def metrics(raw, stats, samples, index, runs):
    first, warm = runs
    start, stop = stats["start"], stats["stop"]
    live = [r for r in samples if start <= r[0] <= stop]
    wall = raw["wall"]
    d.check(stop - start >= wall, "clock nesting")
    return {
        "process_id": index,
        "block": raw["pair"],
        "slot": index % 4,
        "route": raw["route"],
        "load": raw["load"],
        "arrival": first["timing"]["end"],
        "first": first["timing"]["service"],
        "warm": warm["timing"]["service"],
        "closed": wall,
        "closing": wall - raw["close"],
        "gaps": raw["close"] - raw["load"] - sum(x["timing"]["service"] for x in runs),
        "process": stop - start,
        "outside": stop - start - wall,
        "cpu_ns": stats["cpu_ns"],
        "rss_kib": stats["rss_kib"],
        "samples": len(live),
        "peak_mib": max((r[2] for r in live), default="na"),
        "mean_util_pct": sum(r[1] for r in live) / len(live) if live else "na",
    }


def summary(records):
    tables = defaultdict(list)
    times, searches, shapes = {}, {}, defaultdict(list)
    for resource, runs in records:
        tables["processes"].append(resource)
        pair, route = resource["block"], resource["route"]
        times[pair, route] = resource
        for phase, run in zip(PHASES, runs, strict=True):
            searches[run["panel"], phase, route] = run
            loss, c = run["loss"], run["counts"]
            tables["work"].append(
                dict(
                    block=pair,
                    phase=phase,
                    route=route,
                    panel=run["panel"],
                    **run["timing"],
                    **{k: c[k] for k in COUNTS},
                    model_calls=len(run["calls"]) - c["skip"],
                    direct_bytes=run["direct_bytes"],
                    private_bytes=run["extra_bytes"],
                    optimal=loss.count(0),
                    regret=sum(loss),
                    severe=loss.count(2),
                )
            )
            for call in run["calls"]:
                shapes[route, phase, call["rows"], call["mode"]].append(call["ns"])
    for (route, phase, n, mode), values in sorted(shapes.items()):
        tables["shapes"].append(
            {
                "route": route,
                "phase": phase,
                "rows": n,
                "mode": mode,
                "calls": len(values),
                "p95_ns": sorted(values)[(95 * len(values) - 1) // 100],
                "total_ns": sum(values),
                "max_ns": max(values),
            }
        )
    matches = {}
    stable = True
    split = True
    for key in (*PAIRS, *[r + r for r in s.ROUTES]):
        for phase in PHASES if key[0] != key[1] else ("repeat",):
            x, y = (phase, phase) if phase != "repeat" else ("warm", "cold")
            pairs = [(searches[i, x, key[0]], searches[i, y, key[1]]) for i in "ABCD"]
            change = compare(pairs)
            tables["changes"].append(dict(pair=key, phase=phase, **change))
            matches[key, phase] = change["same_labels"]
            if key in ("GU", "SD") or x != y:
                stable &= bool(change["same_labels"] and change["score_runs"] == 0)
            else:
                split &= bool(change["same_labels"])
    # Count actual replay executions, including the second use that captures.
    used = {"S": True, "G": True}
    for (_, _, route), run in searches.items():
        if route not in used:
            continue
        sizes = {c["rows"] for c in run["calls"] if c["mode"] in ("capture", "replay")}
        if route == "S":
            used["S"] &= sizes == {1, 32} and run["counts"]["live_splits"] > 0
        else:
            used["G"] &= 33 in sizes
    wins = {}
    for key in PAIRS:
        for clock in CLOCKS:
            pairs = [
                (times[i, key[0]][clock], times[i, key[1]][clock]) for i in s.PANELS
            ]
            out = screen(pairs)
            phases = (
                PHASES
                if clock in ("closed", "process")
                else ("warm",)
                if clock == "warm"
                else ("cold",)
            )
            rows = [
                sum(
                    searches[p, phase, r]["counts"]["neural_rows"]
                    for phase in phases
                    for p in "ABCD"
                )
                for r in key
            ]
            tables["ratios"].append(
                dict(
                    pair=key,
                    clock=clock,
                    same_labels=int(all(matches[key, phase] for phase in phases)),
                    candidate_rows=rows[0],
                    baseline_rows=rows[1],
                    **out,
                )
            )
            wins[key, clock] = bool(out["speed"])
    for route, required in (("G", ("GU",)), ("S", ("SD", "SU", "SG"))):
        equivalent = stable and (route == "G" or split)
        qualifies = equivalent and used[route]
        warm = all(wins[key, "warm"] for key in required)
        closed = all(wins[key, "closed"] for key in required)
        tables["decision"].append(
            {
                "route": route,
                "stable": int(stable),
                "split_equivalent": int(split),
                "eligible": int(used[route]),
                "warm_speed": int(warm),
                "closed_speed": int(closed),
                "warm_pass": int(qualifies and warm),
                "short_pass": int(qualifies and warm and closed),
            }
        )
    return tables


def render(rows):
    fields = tuple(rows[0])

    def fmt(v):
        return str(v) if type(v) is not float else format(v, ".10g")

    return (
        "\t".join(fields)
        + "\n"
        + "".join("\t".join(fmt(row[k]) for k in fields) + "\n" for row in rows)
    ).encode("ascii")
