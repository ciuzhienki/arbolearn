"""Check the published paired clock summaries independently, then describe sensitivity to timing order."""

import argparse
import csv
from collections import Counter
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
from statistics import median

from clocks import (
    CASES,
    HOSTS,
    LAKE,
    ORDERS,
    PANELS,
    RUNS,
    records,
    replay,
    require,
    seeds,
)


def table(name):
    with (RUNS / "tables" / name).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def compare(name, computed, *index):
    published = table(name)
    keys = [tuple(row[k] for k in index) for row in published]
    require(
        len(keys) == len(computed) and set(keys) == set(computed),
        f"Wrong keys in {name}",
    )
    for key, row in zip(keys, published, strict=True):
        expected = computed[key]
        require(set(expected) == set(row) - set(index), f"Wrong columns in {name}")
        for field, value in expected.items():
            text = f"{float(value):.10g}" if isinstance(value, F) else str(int(value))
            require(row[field] == text, f"Mismatch in {name} at {key}, field {field}")


def both(pairs, test):
    return sum(test(x) and test(y) for x, y in pairs)


def medians(pairs):
    return tuple(median(a) for a in zip(*pairs, strict=True))


def controls(data, k):
    for order in ORDERS:
        for s in "ab":
            vals = [data[p, order][k].control(s) for p in PANELS]
            med = median(vals)
            within = sum(F(4, 5) <= x <= F(5, 4) for x in vals)
            yield order, s, med, within, F(19, 20) <= med <= F(21, 20) and within >= 6


def estimate(data, k):
    sample = [[data[p, o][k] for o in ORDERS] for p in PANELS]
    first = [[s.ratio("first") for s in pair] for pair in sample]
    warm = [[s.ratio("main") for s in pair] for pair in sample]
    ab, ba = medians(warm)
    first_ab, first_ba = medians(first)
    product = median(a * b for a, b in first)
    first_sum = median(
        F(
            sum(x.total("b", "first") for x in pair),
            sum(x.total("a", "first") for x in pair),
        )
        for pair in sample
    )

    def saved(field):
        return median(
            F(
                sum(x.total("a", field) - x.total("b", field) for x in pair),
                2 if field == "first" else 16 * pair[0].pairs,
            )
            for pair in sample
        )

    reduces = all(x.work.visits_b < x.work.visits_a for pair in sample for x in pair)
    wins = both(warm, lambda z: z < 1)
    losses = both(warm, lambda z: z > 1)
    stable = all(row[-1] for row in controls(data, k))
    safe = max(ab, ba) <= F(21, 20) and both(warm, lambda z: z <= F(23, 20)) >= 6
    first_ok = product <= F(36, 25)
    slow = stable and min(ab, ba) > F(21, 20) and losses >= 6
    speed = (
        max(ab, ba) <= F(9, 10)
        and wins >= 7
        and both(warm, lambda z: z <= F(19, 20)) >= 6
    )
    return {
        "all_reduced": reduces,
        "ab": ab,
        "ba": ba,
        "first_ab": first_ab,
        "first_ba": first_ba,
        "first_product": product,
        "first_sum_ratio": first_sum,
        "first_saved_ns": saved("first"),
        "warm_saved_ns": saved("main"),
        "worst": max(max(t) for t in warm),
        "joint_wins": wins,
        "joint_losses": losses,
        "stable": stable,
        "safe": safe,
        "first_ok": first_ok,
        "slow": slow,
        "speed": speed,
        "qualified": reduces and speed and stable and safe and first_ok,
    }


def application(data):
    results = {}
    for release in (0, 1):
        for name in LAKE:
            for stage in ("cold", "warm"):
                use = "main" if stage == "warm" else stage

                def comparison(d, name=name, use=use, release=release):
                    numerator = d["teacher", 32].total("b", use, release)
                    denominator = d[name, 32].total(
                        "a" if name == "teacher" else "b", use, release
                    )
                    return F(numerator, denominator)

                pairs = [[comparison(data[p, o]) for o in ORDERS] for p in PANELS]
                ab, ba = medians(pairs)
                wins = both(pairs, lambda x: x < 1)
                passed = wins >= 7 and (
                    max(ab, ba) <= F(9, 10) if name == "teacher" else max(ab, ba) < 1
                )
                results[name + "_" + stage, str(release)] = {
                    "ab": ab,
                    "ba": ba,
                    "joint_wins": wins,
                    "passed": passed,
                }
    return results


def verify(machine, host):
    work = {
        (chr(97 + p), case, str(budget)): sample.work._asdict()
        for p in PANELS
        for (case, budget), sample in host.samples[p, "ab"].items()
    }
    estimates = {
        (kind, str(budget)): estimate(host.samples, (kind, budget))
        for kind, budget in CASES
    }
    apps = application(host.samples)
    compare("work.tsv", work, "panel", "case", "budget")
    compare(machine + "-cases.tsv", estimates, "case", "budget")
    compare(machine + "-application.tsv", apps, "comparison", "release")
    warm_ok = all(
        r["stable"] and r["safe"] and r["first_ok"] for r in estimates.values()
    )
    warm_ok = warm_ok and all(
        estimates[c, "32"]["qualified"] for c in ("teacher", "one")
    )
    cold_ok = apps["teacher_cold", "1"]["passed"]
    cache_ok = all(apps["lookup_" + stage, "1"]["passed"] for stage in ("cold", "warm"))
    (decision,) = table(machine + "-decision.tsv")
    counts = {
        k: sum(r[k] for r in estimates.values())
        for k in ("stable", "safe", "first_ok", "slow", "qualified")
    }
    counts.update(
        warm_eligible=warm_ok,
        cases=len(CASES),
        teacher=estimates["teacher", "32"]["qualified"],
        repeated=estimates["one", "32"]["qualified"],
        teacher_cold=cold_ok,
        lookup_cold=apps["lookup_cold", "1"]["passed"],
        lookup_warm=apps["lookup_warm", "1"]["passed"],
        eligible=warm_ok and cold_ok and cache_ok,
        visits_a=host.visits["a"],
        visits_b=host.visits["b"],
    )
    for field, value in counts.items():
        require(
            int(decision[field]) == value, f"{machine} decision mismatch for {field}"
        )
    return warm_ok, cold_ok, cache_ok


def pressure(sample, src):
    """Measure sensitivity without changing a clock or repeating a decision."""
    inner, outer = (sample.total(src, field) for field in ("inner", "outer"))
    excess = max(inner, outer) - F(5, 4) * min(inner, outer)
    if excess <= 0:
        return None
    larger = "inner" if inner > outer else "outer"
    values = sorted(
        x.cost for x in sample.calls if x.source == src and x.stage == larger
    )
    return values[-1] - values[-2] >= excess


def instability(samples):
    failures = Counter()
    tails = []
    for k in CASES:
        for order, src, med, within, ok in controls(samples, k):
            if not ok:
                bad_median = not F(19, 20) <= med <= F(21, 20)
                reason = (
                    "both"
                    if bad_median and within < 6
                    else "median"
                    if bad_median
                    else "coverage"
                )
                failures[reason] += 1
                print(
                    f"  Failed {k[0]} {k[1]} {order} {src} median={float(med):.6f} within={within}/8"
                )
            for p in PANELS:
                sensitive = pressure(samples[p, order][k], src)
                if sensitive is not None:
                    tails.append(sensitive)
    print(f"  Failed controls {sum(failures.values())}/52 {dict(failures)}")
    print(
        f"  Outside the band {len(tails)}/416, largest gap covers the excess in {sum(tails)}"
    )


def placement(samples):
    for stage in ("first", "cold", "main"):
        factors = []
        for p in PANELS:
            ab, ba = (
                samples[p, o]["teacher", 32].ratio(stage, stage == "cold")
                for o in ORDERS
            )
            factors.append(sqrt(ba / ab))
        print(
            f"  Teacher {stage} median order factor {median(factors):.6f}, above one on {sum(f > 1 for f in factors)}/8"
        )
    for order in ORDERS:
        deltas = []
        for p in PANELS:
            calls = [
                x
                for x in samples[p, order]["teacher", 32].calls
                if x.source == order[0]
            ]
            (first,) = [x.collect for x in calls if x.stage == "first"]
            main = [x.collect for x in calls if x.stage == "main"]
            deltas.append(first - sum(main) / len(main))
        print(
            f"  Teacher {order} opening source, median first minus warm collection phase {median(deltas) / 1000:.2f} us"
        )


def audit(directory):
    files = records(directory)
    panels = seeds()
    signatures = {}
    hosts = {m: replay(m, files[m], panels, signatures) for m in HOSTS}
    decisions = {m: verify(m, host) for m, host in hosts.items()}
    compare("cost.tsv", {(m,): host.cost for m, host in hosts.items()}, "machine")
    print(
        "Verified 26 case rows, 16 application rows, 104 work rows, and both cost rows."
    )
    for machine, host in hosts.items():
        warm, cold, cache = decisions[machine]
        print(
            f"{machine} warm={warm} cold={cold} over_lookup={cache} visits={host.visits}"
        )
        for method, gaps in host.gaps.items():
            count = sum(x > 0 for x in gaps)
            bound = sum(max(0, x) for x in gaps)
            print(
                f"  Timed wall minus process CPU ({method}) positive in {count}/16, positive sum {bound} ns"
            )
        instability(host.samples)
        placement(host.samples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records",
        required=True,
        type=Path,
        help="Directory containing the paired aarch64.jsonl and x86_64.jsonl records",
    )
    args = parser.parse_args(argv)
    try:
        audit(args.records)
    except (OSError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
        parser.error(f"Cannot verify paired measurements. {exc}")


if __name__ == "__main__":
    main()
