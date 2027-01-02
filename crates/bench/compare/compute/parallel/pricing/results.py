"""Report within-host comparisons without treating stream ticks as replicates."""

import csv
import io
from fractions import Fraction
from statistics import median

import plan as p


def table(rows):
    buf = io.StringIO()
    out = csv.DictWriter(
        buf, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
    )
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue().encode()


def base(job):
    return dict(zip(("key", "orders", "width", "feed", "method"), job, strict=True))


def summary(job, entry, counts):
    calls = entry["calls"]
    (
        gen,
        service,
        check,
        save,
        inbound,
        compare,
        rebuilt,
        patched,
        fallback,
        slots,
        parents,
    ) = map(sum, zip(*calls, strict=True))
    clock = median(c[1] for c in calls[3:])
    prefix = entry["generation"] + entry["prepare"]
    proc = entry["proc"]
    return {
        **base(job),
        "start_ns": proc["start"],
        "elapsed_ns": proc["end"] - proc["start"],
        "cpu_ns": proc["cpu"],
        "rss_kib": proc["rss"],
        "state_bytes": entry["storage"],
        "output_bytes": entry["output"],
        "control_ns": entry["timer"],
        "construction_ns": prefix,
        "first_ns": prefix + calls[0][0] + calls[0][1],
        "cold_service_ns": calls[0][1],
        "second_ns": calls[1][1],
        "third_ns": calls[2][1],
        "first_three_ns": prefix + sum(c[1] for c in calls[:3]),
        "median_ns": clock,
        "resolved": int(
            clock >= 20 * entry["timer"] > 0 and all(c[1] for c in calls[3:])
        ),
        "measured_prefix": int(prefix > 0 and all(c[1] for c in calls[:3])),
        "generation_ns": gen,
        "validation_ns": check,
        "service_ns": service,
        "publish_ns": save + entry["write"] + entry["initial"],
        "audit_ns": entry["audit_ns"],
        "changed": sum(c[0] for c in counts),
        "affected_rows": sum(c[1] for c in counts),
        "compared_rows": compare,
        "rebuilt_rows": rebuilt,
        "patched_rows": patched,
        "fallback_rows": fallback,
        "slot_reductions": slots,
        "parent_merges": parents,
        "incoming_bytes": inbound,
        "published_records": job.reports * 10,
        "digest_bytes": job.size,
    }


def interval(a, b):
    start = a["first_three_ns"] - b["first_three_ns"]
    slope = a["median_ns"] - b["median_ns"]
    if slope > 0:
        return "never" if start > 0 else f"through_{3 + (-start) // slope}"
    if start <= 0:
        return "from_3"
    if slope == 0:
        return "never"
    return f"from_{3 + (start - slope - 1) // (-slope)}"


def compare(methods, candidate, baselines):
    best = min(baselines, key=lambda name: methods[name]["median_ns"])
    row, ref = methods[candidate], methods[best]
    valid = row["resolved"] and ref["resolved"]
    ratio = Fraction(row["median_ns"], ref["median_ns"]) if valid else None
    return {
        **{k: row[k] for k in ("key", "orders", "width", "feed", "method")},
        "against": best,
        "ratio": "" if ratio is None else float(ratio),
        "cold_ratio": row["first_ns"] / ref["first_ns"]
        if min(row["first_ns"], ref["first_ns"]) > 0
        else "",
        "competitive_uses": interval(row, ref)
        if valid and row["measured_prefix"] and ref["measured_prefix"]
        else "unresolved",
    }, ratio


def verdict(ratios, limit):
    if any(x is None for x in ratios):
        return "unresolved"
    if all(x <= limit for x in ratios):
        return "candidate"
    if all(x >= 1 for x in ratios):
        return "no_advantage"
    return "unresolved"


def gates(cases, dev):
    if dev:
        return [{"outcome": "development_only"}]
    output = []
    for n, w in p.PRIMARY:
        for test, limit in (("fusion", Fraction(9, 10)), ("tree", Fraction(4, 5))):
            group = [r for r in cases if r[:3] == (n, w, test)]
            p.require(len(group) == 4, "missing comparison")
            ratios = [x[3] for x in group]
            factors = [x[4] for x in group]
            verdict_string = verdict(ratios, limit)
            if test == "fusion":
                locality = "outside_scope"
            elif all(x is not None and x >= Fraction(5, 4) for x in factors):
                locality = "observed"
            else:
                locality = "unresolved"
            output.append(
                {
                    "orders": n,
                    "width": w,
                    "hypothesis": test,
                    "outcome": verdict_string,
                    "locality": locality,
                    "worst": "" if None in ratios else float(max(ratios)),
                }
            )
    return output


def analyze(rows, refs, dev):
    matrix = []
    groups = {}
    for job, item in rows.items():
        ref = refs[job._replace(method="oracle")]
        entry = summary(job, item, ref["evidence"]["counts"])
        matrix.append(entry)
        if job.method != "oracle":
            groups.setdefault(job[:-1], {})[job.method] = entry
    comparisons = []
    controls = []
    fastest = []
    primary = []
    cases = []
    for (key, n, w, feed), by in groups.items():
        for contract, max_only in (("three", False), ("max", True)):
            applicable = [by[k] for k in p.METHODS if (k in p.MAX) == max_only]
            best = min(applicable, key=lambda r: r["median_ns"])
            fastest.append(
                {
                    **{k: best[k] for k in ("key", "orders", "width", "feed")},
                    "contract": contract,
                    "method": best["method"],
                    "median_ns": best["median_ns"],
                    "resolved": best["resolved"],
                    "first_ns": best["first_ns"],
                    "state_bytes": best["state_bytes"],
                }
            )
        if feed in p.SPARSE or feed == "hold":
            for left, right in (
                ("separate", "skip3"),
                ("joint", "skip"),
                ("max", "skipmax"),
            ):
                row, rate = compare(by, left, (right,))
                row["fold"] = "" if rate is None else float(max(rate, 1 / rate))
                controls.append(row)
        scans = ("separate", "joint", "skip3", "skip")
        for method, others in [
            ("joint", ("separate", "skip3")),
            ("joint", ("separate",)),
            ("tree", (*scans, "update")),
            ("update", scans),
            ("maxtree", ("max", "skipmax", "maxupdate")),
            ("maxupdate", ("max", "skipmax")),
        ]:
            contrast, ratio = compare(by, method, others)
            contrast["alternatives"] = ",".join(others)
            comparisons.append(contrast)
            if dev or (n, w) not in p.PRIMARY:
                continue
            label = None
            interaction = None
            if feed == "refresh" and method == "joint" and len(others) == 2:
                label = "fusion"
            if feed == "spread" and method == "tree":
                label = "tree"
                cluster = groups[key, n, w, "cluster"]
                _, other = compare(cluster, method, others)
                if ratio is not None and other is not None:
                    interaction = other / ratio
            if label is not None:
                cases.append((n, w, label, ratio, interaction))
                primary.append(
                    {
                        **contrast,
                        "hypothesis": label,
                        "interaction": ""
                        if interaction is None
                        else float(interaction),
                    }
                )
    tables = {
        "matrix": matrix,
        "comparisons": comparisons,
        "controls": controls,
        "fastest": fastest,
        "gates": gates(cases, dev),
    }
    if primary:
        tables["primary"] = primary
    return {name + ".tsv": table(items) for name, items in tables.items()}
