# usage: python3 -BS review_design.py --records DIR [--workers 1]
"""Check all sealed groups before interpreting expected returns."""

import argparse
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import audit_design as audit
from worker import LAYOUTS, READS, TASKS, sha

# isort: split
from intervals import critical
from tables_first import bottom, changes, cross, sections, table, uncertainty, upper
from world import N, require

SCHEDULES = (("B", "I"), ("B", "Extra"), ("D", "I"), ("D", "Extra"), ("D", "B"))
DATES = ((3, 4), (18, 24))
ALPHA = critical(N, 0.05 / 8)
T95 = critical(N, 0.025)
ADJUSTED = critical(N, 0.025 / 40)


class Scope:
    def __init__(self, world, rows):
        self.raw, _, worst, _, support, states = zip(*rows, strict=True)
        self.calls = st.fmean(support), st.fmean(states)
        self.z = [(x - world.uniform) / world.gap for x in self.raw]
        self.worst = max(worst)
        self.regret = [world.top - r for r in self.raw]
        self.high = sum(r >= world.gap / 2 for r in self.regret)

    def row(self):
        return (
            *self.calls,
            st.fmean(self.raw),
            uncertainty(self.raw),
            *sections(self.raw, st.fmean),
            bottom(self.raw),
            min(self.raw),
            st.fmean(self.z),
            bottom(self.z),
            st.fmean(self.regret),
            self.worst,
            self.high,
            upper(self.high, N, 0.05),
        )


class Contrast:
    def __init__(self, x, y):
        self.raw = changes(x.raw, y.raw)
        self.z = changes(x.z, y.z)
        self.tail = bottom(x.z) - bottom(y.z)
        self.excess = x.high - y.high

    def row(self):
        v = self.raw
        d = st.fmean(v)
        s = uncertainty(v)
        return (
            d,
            s,
            d - T95 * s,
            d + T95 * s,
            d - ADJUSTED * s,
            d + ADJUSTED * s,
            st.fmean(self.z),
            self.tail,
            self.excess,
            sum(x > 0 for x in v),
            v.count(0),
            sum(x < 0 for x in v),
            min(v),
            max(v),
            bottom(v),
            sum(x >= 0.025 for x in v),
            sum(x <= -0.025 for x in v),
        )


def gate(groups, margin):
    values = [st.fmean(group) for group in zip(*(r.z for r in groups), strict=True)]
    mean = st.fmean(values)
    error = uncertainty(values)
    bound = mean - ALPHA * error
    a, b = sections(values, st.fmean)
    worst = min(st.fmean(r.z) for r in groups)
    tail = min(r.tail for r in groups)
    risk = max(r.excess for r in groups)
    passed = (
        mean > margin
        and bound > 0
        and min(a, b) > 0
        and worst >= -0.02
        and tail >= -0.05
        and risk <= 4
    )
    return mean, error, bound, a, b, worst, tail, risk, int(passed)


def outcomes(sample):
    methods = []
    pairs = []
    both = []
    cells = {}
    for t in TASKS:
        m = audit.env(t)
        logs = sample[t]
        require(len(logs) == N, "sample size")
        agents = {}
        for j, (name, k) in enumerate(READS):
            r = Scope(m, [row[j] for row in logs])
            agents[name, k] = r
            methods.append((t, name, k, 30 * k, N, m.top, m.uniform, *r.row()))
        for p, q in SCHEDULES:
            groups = []
            for k, extra in DATES:
                name, stop = ("I", extra) if q == "Extra" else (q, k)
                r = Contrast(agents[p, k], agents[name, stop])
                cells.setdefault((k, p, q), []).append(r)
                groups.append(r.raw)
                pairs.append((t, p, k, q, stop, N, *r.row()))
            both.append((t, p, q, N, *cross(*groups)))
    gates = {
        (k, p, q): gate(rows, 0.01 if q == "B" else 0.02)
        for (k, p, q), rows in cells.items()
    }
    results = []
    for (k, p, q), row in gates.items():
        clears = int(p != "D" or gates[k, "D", "B"][-1])
        results.append((k, p, q, N, *row, int(row[-1] and clears)))
    return {
        "policies.tsv": table(
            "task method sweeps requests n optimum uniform observed_pairs observed_states mean se block_a block_b low10 worst mean_z low10_z regret worst_start_regret high upper95",
            methods,
        ),
        "pairs.tsv": table(
            "task candidate sweeps reference reference_sweeps n delta se low high adjusted_low adjusted_high mean_z tail_z high_excess wins ties losses worst best paired_low10 large_gains large_losses",
            pairs,
        ),
        "joint.tsv": table(
            "task candidate reference n loss_early loss_late loss_both loss_either gain_early gain_late gain_both gain_either",
            both,
        ),
        "summary.tsv": table(
            "sweeps candidate reference n mean_z se lower block_a block_b worst_mean worst_tail max_excess passes_pair qualifies",
            results,
        ),
    }


def costs(info, results):
    design = []
    for i, layout in enumerate(LAYOUTS):
        order = info["plans"][i][0]
        for j, (k, _) in enumerate(DATES):
            trace = order[: 10 * k]
            live = sum(s % 6 < 4 for s in trace)
            elapsed = info["prefix_ns"][2 * i + j]
            require(0 < elapsed <= info["design_ns"], "design time")
            design.append(
                (
                    1 if layout[1] == 1 else 7,
                    k,
                    len(trace),
                    len(set(trace)),
                    len(trace) * 30,
                    len(trace) * 20,
                    len(trace),
                    live,
                    0,
                    elapsed,
                )
            )
    rows = []
    for (label, t, data, used, peak), meta in zip(
        results, info["processes"], strict=True
    ):
        n = len(data)
        reads = n * sum(30 * k for _, k in READS)
        require(n * 720 <= used <= n * 1800, "request accounting")
        rows.append(
            (
                label,
                t,
                n,
                720 * n,
                540 * n,
                540 * n,
                used,
                reads,
                len(READS) * n,
                6 * len(READS) * n,
                meta[2],
                meta[3],
                meta[5],
                f"{peak:.3e}",
            )
        )
    return {
        "design.tsv": table(
            "extra_anchor_eighths sweeps chosen distinct reward_scores live_scores reward_updates live_updates factorizations cumulative_ns",
            design,
        ),
        "costs.tsv": table(
            "block task histories iid_calls balanced_calls design_calls unique_draws cumulative_reads fits factorizations wall_ns cpu_ns check_cpu_ns max_error",
            rows,
        ),
    }


def review(path, workers):
    info, jobs = audit.packets(path)
    require(1 <= workers <= 8, "audit workers")
    if workers == 1:
        results = list(map(audit.group, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(audit.group, jobs))
    sample = {t: [] for t in TASKS}
    for _, task, rows, _, _ in results:
        sample[task].extend(rows)
    return (
        outcomes(sample)
        | costs(info, results)
        | {
            "observations.sha256": f"{info['observations']}  fits\n",
            "records.sha256": "".join(
                f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(path.iterdir())
            ),
        }
    )


def run(opts):
    if not opts.write and not opts.retrained:
        audit.ref.verify_manifest(audit.HERE / "records.sha256", opts.records)
    tables = review(opts.records, opts.workers)
    if opts.write:
        opts.write.mkdir(exist_ok=False)
    for name, body in tables.items():
        if opts.write:
            (opts.write / name).write_text(body)
        elif not opts.retrained or name not in (
            "costs.tsv",
            "design.tsv",
            "records.sha256",
        ):
            require((audit.HERE / name).read_text() == body, name)
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path)
    mode.add_argument("--retrained", action="store_true")
    run(p.parse_args())
