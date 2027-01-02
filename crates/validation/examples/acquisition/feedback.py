"""Replay each acquisition index. Emit the new panel and summarize contrasts."""

import csv
import math
import statistics
import struct
import sys
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[4] / "docs/design/details/acquisition.csv"
DEVELOPMENT = range(8)
ORIGINAL = range(40_000, 40_032)
FRESH = range(41_000, 41_032)
CONTROLS = ("Zero", "Adaptive")
FIELDS = ("seed", "rule", "review_loss", "test_loss", "accuracy", "work", "regressions")


def require(check, message):
    if not check:
        raise ValueError(message)


def unpack(row):
    purchases = []
    for field in row["purchases"].split("|"):
        state, gain = field.split(":")
        cosine, _, _ = struct.unpack(">fff", bytes.fromhex(state))
        purchases.append((state, int(cosine < 0), float(gain)))
    require(len({p[0] for p in purchases}) == len(purchases) == 21, "bad purchases")
    return purchases


def replay(row, purchases, scale, samples):
    """Use the actual prefix for both the raw and zero-feedback comparisons."""
    rule = row["rule"]
    require(math.isclose(scale, float(row["scale"]), rel_tol=1e-14), "wrong scale")
    upper = int(row["upper"])
    pool = [upper, 96 - upper]
    visits, total = [0, 0], [0.0, 0.0]
    changed = scans = regressions = 0
    for t, (_, arm, gain) in enumerate(purchases):
        require(min(pool) > 0, "missing half")
        # Two quotes, one label, all fit rows, and a validation pass.
        cost = [2 + n + 24 + (13 + t) + 32 for n in pool]
        if t < 2:
            best = min(range(2), key=lambda i: (visits[i], cost[i], i))
        else:
            mean = [total[i] / visits[i] for i in range(2)]
            bonus = [math.sqrt(2 * math.log1p(t) / n) for n in visits]
            rate = [(mean[i] + bonus[i]) / cost[i] for i in range(2)]
            require(max(rate) > 0, "no positive index")
            best = max(range(2), key=lambda i: (rate[i], -cost[i], -i))
            # With zero means, the common numerator cancels after squaring.
            zero = min(range(2), key=lambda i: (visits[i] * cost[i] ** 2, cost[i], i))
            changed += best != zero
            samples.append((abs(mean[arm]), bonus[arm]))
        require(best == arm, f"wrong allocation at {row['seed']} {rule} {t}")
        require(-1 <= gain <= 1, "invalid gain")
        scans += pool[arm]
        pool[arm] -= 1
        visits[arm] += 1
        regressions += gain < 0
        if rule != "Zero":
            total[arm] += gain / (scale + abs(gain)) if scale else gain
    # The second purchase quotes only the uncovered half.
    work = 140 * 5 + 96 + 65 * 24 + 495 + 704 + scans + 41
    require(work == int(row["work"]) <= 5823, "wrong work")
    require(regressions == int(row["regressions"]), "wrong regression count")
    return changed


def contrast(rule, base, seeds, table, samples):
    rows = [table[s, rule] for s in seeds]
    gaps = [
        float(table[s, rule]["test_loss"]) - float(table[s, base]["test_loss"])
        for s in seeds
    ]
    info = {
        "mean": statistics.fmean(gaps),
        "se": statistics.stdev(gaps) / math.sqrt(len(gaps)),
        "wins": sum(x < -1e-12 for x in gaps),
        "losses": sum(x > 1e-12 for x in gaps),
    }
    if base == "Zero":
        values = samples[rule]
        ratios = [m / b for m, b in values]
        info.update(
            eligible=len(values),
            changes=sum(r["changes"] for r in rows),
            orders=sum(r["different_steps"] > 0 for r in rows),
            sets=sum(r["replaced"] > 0 for r in rows),
            replaced=sum(r["replaced"] for r in rows),
            mean_median=statistics.median(m for m, _ in values),
            bonus_median=statistics.median(b for _, b in values),
            ratio_median=statistics.median(ratios),
            ratio_max=max(ratios),
        )
    print(seeds.start, rule, "minus", base, info, file=sys.stderr)


def check(source):
    with ARCHIVE.open() as f:
        controls = {(int(r["seed"]), r["rule"]): r for r in csv.DictReader(f)}
    rows = list(csv.DictReader(source))
    raw = {(int(r["seed"]), r["rule"]): r for r in rows}
    expected = {
        (seed, rule)
        for seeds in (DEVELOPMENT, ORIGINAL, FRESH)
        for seed in seeds
        for rule in CONTROLS
    } | {(seed, "Calibrated") for seed in FRESH}
    require(len(raw) == len(rows) and set(raw) == expected, "bad schedule list")
    traces = {key: unpack(r) for key, r in raw.items()}
    scale = statistics.fmean(
        abs(g) for s in DEVELOPMENT for _, _, g in traces[s, "Adaptive"][:2]
    )
    require(scale > 0, "no development signal")
    print("Development scale", scale, file=sys.stderr)
    table = {}
    for seeds in (DEVELOPMENT, ORIGINAL, FRESH):
        samples = {r: [] for r in (*CONTROLS, "Calibrated")}
        for s in seeds:
            zero = traces[s, "Zero"]
            for rule in samples:
                if (s, rule) not in raw:
                    continue
                row, trace = raw[s, rule], traces[s, rule]
                require(trace[:2] == zero[:2], "feedback changed coverage")
                require(row["upper"] == raw[s, "Zero"]["upper"], "different pool")
                changes = replay(
                    row, trace, scale if rule == "Calibrated" else 0, samples[rule]
                )
                result = {k: row[k] for k in FIELDS}
                if seeds != FRESH:
                    archived = controls[s, rule]
                    require(all(archived[k] == result[k] for k in FIELDS), "bad replay")
                ids = [p[0] for p in trace]
                reference = [p[0] for p in zero]
                result.update(
                    changes=changes,
                    different_steps=sum(
                        x != y for x, y in zip(ids, reference, strict=True)
                    ),
                    replaced=len(set(ids) - set(reference)),
                )
                table[s, rule] = result
        if seeds != DEVELOPMENT:
            contrast("Adaptive", "Zero", seeds, table, samples)
        if seeds == FRESH:
            contrast("Calibrated", "Zero", seeds, table, samples)
            contrast("Calibrated", "Adaptive", seeds, table, samples)
    return [r for (s, _), r in table.items() if s in FRESH]


if __name__ == "__main__":
    output = check(sys.stdin)
    writer = csv.DictWriter(sys.stdout, list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
