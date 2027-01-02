"""Estimate transition savings separately from time and policy quality."""

import math
from fractions import Fraction
from statistics import median

from audit import DEN, labels
from runs import METHODS, PASSES, RATES, WIDTHS, require


def tab(rows):
    def field(x):
        return f"{float(x):.10g}" if isinstance(x, (float, Fraction)) else str(x)

    names = tuple(rows[0])
    text = ["\t".join(names)]
    for row in rows:
        require(tuple(row) == names, "table columns")
        text.append("\t".join(map(field, row.values())))
    return ("\n".join(text) + "\n").encode()


def advance(panel):
    baseline = sum(rows["Plain"].steps for rows in panel.queries.values())
    actual = sum(rows["Scan"].steps for rows in panel.queries.values())
    return 10 * actual <= 9 * baseline


def rank(n):
    tails = 0
    for i in range(n):
        tails += math.comb(n, i)
        if 640 * tails > 1 << n:
            return i
    raise ValueError("unbounded order statistic")


def report(sample):
    k = rank(len(sample))
    require(k > 0, "too few validation blocks")
    return sorted(sample)[k - 1], sorted(sample)[-k]


def times(q):
    return median(q.times)


def contrasts(panel, w, m, validation):
    saving = []
    ratio = []
    for i in panel.states:
        rows = [panel.queries[i, w, q, j] for q in RATES for j in range(2)]
        steps = sum(r[m].steps for r in rows)
        saving.append(1 - Fraction(steps, sum(r["Plain"].steps for r in rows)))
        ratio.append(
            Fraction(
                sum(times(r[m]) for r in rows), sum(times(r["Plain"]) for r in rows)
            )
        )
    result = {
        "width": w,
        "method": m,
        "n": len(saving),
        "saved": median(saving),
        "ratio": median(ratio),
    }
    if validation:
        sl, sh = report(saving)
        tl, th = report(ratio)
        valid = 5 * sl >= 1
        flags = ("yes" if valid else "no", "yes" if valid and 10 * th < 9 else "no")
    else:
        sl = sh = tl = th = "NA"
        flags = ("NA", "NA")
    return {
        **result,
        "saved_low": sl,
        "saved_high": sh,
        "ratio_low": tl,
        "ratio_high": th,
        "work": flags[0],
        "latency": flags[1],
    }


def workload(panel, w, m):
    cases = [r for (_, width, _, _), r in panel.queries.items() if width == w]
    sample = [r[m] for r in cases]
    n = len(sample)
    steps = sum(x.steps for x in sample)
    removed = n * 192 * w - steps
    ns = sum(times(x) for x in sample)
    baseline = sum(times(r["Plain"]) for r in cases)
    stop = sum(x.stops for x in sample)
    per_depth = [sum(x.groups[k] for x in sample) for k in range(24)]
    rounds = sum(sum(t > 0 for t in x.groups) for x in sample)
    info = {
        "n": n,
        "steps": steps,
        "charged": PASSES * steps,
        "audit_steps": steps if m == "Plain" else 0,
        "feedback": steps - n * w * 8,
        "physical_shortfalls": sum(x.physical for x in sample),
        "logical_shortfalls": sum(sum(x.failures) for x in sample)
        if not stop
        else "NA",
        "stopped": stop,
        "scenarios": n * w,
        "rounds": rounds / n,
        "rows_per_round": steps / rounds,
        "active": steps / (n * 192 * w),
        "mean_steps": steps / n,
        "median_us": median(times(x) for x in sample) / 1000,
        "steps_s": steps * 1e9 / ns,
        "decisions_s": n * 1e9 / ns,
        "break_even_ns": max(0, ns - baseline) / removed if removed else "NA",
    }
    return info, {f"d{k}": s / n for k, s in enumerate(per_depth)}


def quality(panel, w, q, mode):
    scores = []
    for i, s in panel.states.items():
        row = labels()[s, q]
        action = panel.queries[i, w, q, mode]["Plain"].action
        choice = row[action]
        scores.append((choice, choice.cost - min(x.cost for x in row)))
    mass = len(scores) * DEN
    return {
        "width": w,
        "q": q,
        "layout": "scrambled" if mode else "ordered",
        "n": len(scores),
        "regret": sum(g for _, g in scores) / mass,
        "best": sum(g == 0 for _, g in scores),
        "severe": sum(g >= 32 * DEN for _, g in scores),
        "worst": max(g for _, g in scores) / DEN,
        **{
            k: sum(getattr(x, k) for x, _ in scores) / mass
            for k in ("cost", "shortfall", "repeat", "spike", "tail")
        },
    }


def offline(panel, q):
    table = [
        v
        for (op, _, rate), v in panel.references.items()
        if rate == q and op == "table"
    ]
    cold = [
        v for (op, _, rate), v in panel.references.items() if rate == q and op == "cold"
    ]

    def average(items):
        return sum(median(row[1:6]) for row in items) / len(items)

    setup = average(table)
    lookup = sum(median(row[6:]) for row in table) / (512 * len(table))
    cold_work = sum(r[0] for r in cold)
    all_work = sum(r[0] for r in table)
    info = {
        "q": q,
        "cold_steps": cold_work / len(cold),
        "cold_us": average(cold) / 1000,
        "setup_steps": all_work // 4,
        "setup_us": setup / 1000,
        "lookup_ns": lookup,
        "charged": PASSES * (cold_work + all_work),
    }
    cuts = []
    for w in WIDTHS:
        for m in METHODS:
            sample = [
                r[m]
                for (_, width, rate, _), r in panel.queries.items()
                if rate == q and width == w
            ]
            ns = sum(times(x) for x in sample) / len(sample)
            work = sum(x.steps for x in sample) / len(sample)
            cuts.append(
                {
                    "q": q,
                    "width": w,
                    "method": m,
                    "query_us": ns / 1000,
                    "roots_time": math.ceil(setup / (ns - lookup))
                    if ns > lookup
                    else "NA",
                    "roots_steps": math.ceil(info["setup_steps"] / work),
                }
            )
    return info, cuts


def export(panels):
    tests, work, depth, risk, refs, amortize, runs = [], [], [], [], [], [], []
    for stage, panel in panels.items():
        tag = {"stage": stage}
        runs.append(
            {
                **tag,
                **{
                    k: panel.meta[k]
                    for k in (
                        "elapsed_ns",
                        "cpu_ns",
                        "worker_ns",
                        "rss_kib",
                        "worker_peak_kib",
                        "charged",
                        "system",
                        "arch",
                        "python",
                    )
                },
                **dict(
                    zip(("tape", "row", "groups", "table"), panel.sizes, strict=True)
                ),
            }
        )
        for w in WIDTHS:
            for m in METHODS:
                info, curve = workload(panel, w, m)
                key = {**tag, "width": w, "method": m}
                work.append({**key, **info})
                depth.append({**key, **curve})
                if m != "Plain":
                    tests.append(
                        {**tag, **contrasts(panel, w, m, stage == "validation")}
                    )
            for q in RATES:
                risk.extend({**tag, **quality(panel, w, q, j)} for j in (0, 1))
        for q in RATES:
            info, cuts = offline(panel, q)
            refs.append({**tag, **info})
            amortize.extend({**tag, **r} for r in cuts)
    return {
        "contrast.tsv": tab(tests),
        "work.tsv": tab(work),
        "depth.tsv": tab(depth),
        "quality.tsv": tab(risk),
        "exact.tsv": tab(refs),
        "amortize.tsv": tab(amortize),
        "runs.tsv": tab(runs),
    }
