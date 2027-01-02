"""Frozen comparisons and descriptive outputs from completed observations."""

from statistics import mean, median

from costs import IDS, costs, resident, telemetry
from records import decode
from workload import BUDGETS, NAMES, PANELS, SIZES, WIDTHS, require

FORMAT = {
    "paired": "w b n method median_a median_b median lo hi flips_serial flips_cpu max_abs speed",
    "shape": "w b n count levels padding max_depth mean_depth coverage covered_opt missed within",
    "decisions": "w b n method count return_ticks regret hits loss4 loss4_vs_C worst_vs_C host_flips worst_flip",
    "clocks": "w b n method batch_ns roots_s transitions_s forecasts launches reads output_bytes tree table scratch resident",
    "host": "key choice table_ns pack_ns solve_ns solve_edges solve_bytes direct_ns lookup_ns tracking_ns serial_ns f4_ns f8_ns first_C_ns",
    "caps": "w n ref_budget method C_ns C_regret C_tree timed_regret timed_b matched_ns matched_b capped_regret capped_b",
    "load": "n method batches process_ns sustained_ns roots_s samples settled idle_pct idle_MiB peak_MiB busy_pct watts MHz cap_MiB under_cap",
}


def paired(w, b, n, pair):
    for i in (2, 3):
        data = [
            [t / s for t, s in zip(run.pairs[i], run.pairs[1], strict=True)]
            for run in pair
        ]
        ma, mb = map(median, data)
        ratios = sorted(data[0] + data[1])
        require(len(ratios) == 32, "timed group count")
        lo, hi = ratios[6], ratios[25]
        changes = sum(
            x != y
            for r in pair
            for x, y in zip(r.actions[1], r.actions[i], strict=True)
        )
        flips = sum(r.flips[j][0] for r in pair for j in (1, i))
        error = max(r.errors[j] for r in pair for j in (0, i - 1))
        ok = ma < 1 and mb < 1 and hi < 0.9 and changes == flips == 0
        yield (
            w,
            b,
            n,
            NAMES[i],
            ma,
            mb,
            median(ratios),
            lo,
            hi,
            changes,
            flips,
            error,
            int(ok),
        )


def shape(w, b, n, pair):
    depths, missed, within, coverage = [], [], [], []
    levels = [x + y for x, y in zip(*(r.levels for r in pair), strict=True)]
    for run in pair:
        for _, _, q, actions, counts, _, depth in run.roots:
            best = max(v for c, v in zip(counts, q, strict=True) if c)
            depths.append(depth)
            coverage.append(sum(c > 0 for c in counts) / w)
            missed.append(max(q) - best)
            within.append(best - q[actions[3]])
    require(min(within) >= 0 and max(depths) < len(levels), "covered selection")
    return (
        w,
        b,
        n,
        len(depths),
        ",".join(map(str, levels)),
        sum(r.model[-1] for r in pair),
        max(depths),
        mean(depths),
        mean(coverage),
        missed.count(0),
        mean(missed),
        mean(within),
    )


def evaluate(w, b, n, pair, method):
    gain, loss, relative, flips = [], [], [], []
    for run in pair:
        if method in ("direct", "DP"):
            picks = [r[3][int(method == "DP")] for r in run.roots]
        else:
            picks = run.actions[method]
            flips.append(run.flips[method])
        for r, a, c in zip(run.roots, picks, run.actions[10], strict=True):
            q = r[2]
            gain.append(q[a])
            loss.append(max(q) - q[a])
            relative.append(q[c] - q[a])
    name = NAMES[method] if isinstance(method, int) else method
    return (
        w,
        b,
        n,
        name,
        len(loss),
        mean(gain),
        mean(loss),
        loss.count(0),
        sum(x >= 4 for x in loss),
        sum(x >= 4 for x in relative),
        max(0, max(relative)),
        sum(t[0] for t in flips),
        max((t[1] for t in flips), default=0),
    )


def render(value):
    return format(value, ".10g") if isinstance(value, float) else str(value)


def table(name, rows):
    fields = FORMAT[name].split()
    lines = ["\t".join(fields)]
    for row in rows:
        require(len(row) == len(fields), f"field count in {name}")
        lines.append("\t".join(map(render, row)))
    return ("\n".join(lines) + "\n").encode()


def analyze(cells, payload, sensors, reveals):
    runs = decode(payload, cells)
    tables = {n: [] for n in FORMAT}
    jobs = {}
    latency, regret = {}, {}
    for w in WIDTHS:
        for n in SIZES:
            for b in BUDGETS:
                cell = (w, b, n)
                pair = jobs[cell] = [runs[f"{k}-{w}-{b}-{n}"] for k in PANELS]
                for k, run in zip(PANELS, pair, strict=True):
                    key = f"{k}-{w}-{b}-{n}"
                    base = runs[f"{k}-{w}-32-1024"]
                    require(
                        all(
                            r[:3] == o[:3]
                            for r, o in zip(run.roots, base.roots[:n], strict=True)
                        ),
                        "panel changed",
                    )
                    m = run.model
                    tables["host"].append(
                        (
                            key,
                            run.fixed,
                            m[3],
                            m[7],
                            m[4],
                            m[5],
                            m[6],
                            *run.cpu,
                            run.cold,
                        )
                    )
                tables["paired"].extend(paired(w, b, n, pair))
                tables["shape"].append(shape(w, b, n, pair))
                for i, line in enumerate(resident(cell, pair)):
                    latency[(*cell, i)] = line[4]
                    tables["clocks"].append(line)
                for method in ("direct", "DP", *IDS):
                    quality = evaluate(w, b, n, pair, method)
                    regret[(*cell, method)] = quality[6]
                    tables["decisions"].append(quality)
    tables["caps"].extend(costs(jobs, latency, regret))
    profiles = sorted(telemetry(sensors, runs, reveals))
    ceilings = {r[0]: r[10] for r in profiles if r[1] == "fixed"}
    for row in profiles:
        cap = ceilings[row[0]]
        tables["load"].append((*row, cap, int(row[10] <= cap)))
    return {f"{key}.tsv": table(key, rows) for key, rows in tables.items()}
