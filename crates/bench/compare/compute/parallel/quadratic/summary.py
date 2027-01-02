"""Aggregate paired control outcomes, costs and particle ancestry."""

from collections import defaultdict
from functools import cache
from math import atan, cos, fsum, pi, sin, sqrt
from statistics import stdev

from ledger import first_readouts, inner_losses
from plans import CHEAP, CONTROL, GROUPS, INNER, PARTICLE, RUST, aliases
from plant import BUDGETS, require


def mean(xs):
    items = list(xs)
    return fsum(items) / len(items)


def tsv(heading, rows):
    def fmt(x):
        return f"{x:.10f}" if isinstance(x, float) else str(x)

    names = heading.split()
    out = [names]
    for row in rows:
        require(len(row) == len(names), "column count")
        out.append(map(fmt, row))
    return "".join("\t".join(row) + "\n" for row in out).encode()


@cache
def critical(df, alpha=0.05 / 4):
    # Integrate cos(theta)^(df-1) under t = sqrt(df) tan(theta).
    def area(theta):
        n = df - 1
        s, c = sin(theta), cos(theta)
        v = s if n % 2 else theta
        for k in range(n % 2 + 2, n + 1, 2):
            v = (s * c ** (k - 1) + (k - 1) * v) / k
        return v

    threshold = (1 - alpha) * area(pi / 2)
    lo, hi = 0, 1000
    for _ in range(64):
        mid = (lo + hi) / 2
        if area(atan(mid / sqrt(df))) < threshold:
            lo = mid
        else:
            hi = mid
    return hi


def groups(rows):
    result = defaultdict(list)
    for t in rows:
        result[t.budget, t.case.noisy].append(t)
    return result


def rank(data, methods):
    return sorted((mean(t.loss(m) for t in data), m) for m in methods)


def pick(rows):
    chosen, result = {}, []
    for b in BUDGETS:
        data = groups(rows)[b, 0]
        for name, methods in GROUPS.items():
            (x, m), (y, _), *_ = rank(data, methods)
            chosen[b, name] = m
            result.append((b, name, m, len(methods), x, y - x))
    return chosen, tsv("budget family method candidates loss gap", result)


def quality(data, m):
    x = [t.loss(m) for t in data]
    if m == "Mean":
        menu = ("-",) * 4
    else:
        menu = (
            sum(t.loss(m) == t.floor() for t in data),
            mean(t.floor() for t in data),
            mean(t.offer(m) - t.floor() for t in data),
            mean(t.loss(m) - t.offer(m) for t in data),
        )
    return (
        mean(t.best - t.unit * t.loss(m) for t in data),
        mean(t.unit * t.loss(m) for t in data),
        mean(x),
        max(x),
        *menu,
        mean(t.plays[m].tried.bit_count() for t in data),
    )


def costs(data, m):
    plays = [t.plays[m] for t in data]
    p = plays[0]
    name = m.removeprefix("Fresh")
    require(all(r[2:5] == p[2:5] for r in plays), "variable cost")
    observed = [t.plays[m].elapsed for t in data if m not in aliases(t.case)]
    elapsed = mean(observed)
    parents = p.uniforms if name in INNER else 0
    fresh = name != m
    outcomes = mean(r.tried.bit_count() for r in plays)
    if fresh:
        outcomes = 6 if name in INNER else p.calls // int(name[-1])
    return (
        "Rust" if m in RUST else "Python",
        p.calls,
        p.rows,
        p.gaussians,
        p.calls * data[0].case.noisy,
        outcomes * data[0].case.noisy,
        mean(r.uniforms for r in plays),
        parents,
        mean(r.depth for r in plays),
        mean(r.lengths / (r.calls or 1) for r in plays),
        len(observed),
        elapsed,
        p.calls * 1e9 / elapsed,
        1e9 / elapsed,
    )


def particle(data, m):
    n = PARTICLE[m][0]
    rounds = data[0].budget // n
    pieces = list(zip(*(t.plays[m].details for t in data), strict=True))
    nodes, roots, raw, merged = [mean(x) / rounds for x in pieces]
    return n, rounds, roots, nodes, nodes / n, raw / n, merged / n


def ancestry(data, m):
    survive = []
    inner = defaultdict(list)
    for t in data:
        trace = list(inner_losses(t, m))
        live = [f.arm for s, f, _ in trace if s == 2]
        survive.append(min(t.losses[a] for a in live) == t.floor())
        for s, f, i in trace:
            inner[s].append(
                (
                    f.mid_ess / f.n,
                    f.last_ess / f.n,
                    f.mid_parents / f.n,
                    f.last_parents / f.n,
                    f.mid_mask.bit_count() / f.n,
                    f.last_mask.bit_count() / f.n,
                    1 - (f.mid_mask >> i & 1),
                    1 - (f.last_mask >> i & 1),
                )
            )
    for s, rows in inner.items():
        yield (
            s,
            len(rows),
            sum(survive),
            *(mean(col) for col in zip(*rows, strict=True)),
        )


def horizon(data, m):
    for critic in (0, 1):
        rows = [t for t in data if t.case.critic == critic]
        items = []
        for t in rows:
            arms, stale, corrected = first_readouts(t, m)
            items.append(
                (
                    stale / 4,
                    corrected / 4,
                    *(t.losses[i] for i in arms),
                    int(arms[0] != arms[1]),
                    int(arms[0] != arms[2]),
                )
            )
        yield (critic, len(items), *(mean(col) for col in zip(*items, strict=True)))


def change(data, m, c):
    return [t.loss(c) - t.loss(m) for t in data]


def primary(data, m, c):
    by_block = defaultdict(list)
    plants = defaultdict(list)
    priors = defaultdict(list)
    for t in data:
        by_block[t.index].append(t.loss(c) - t.loss(m))
        plants[t.case.delay].append(t)
        priors[t.case.prior].append(t)
    require(
        len(by_block) == 40 and all(len(r) == 8 for r in by_block.values()),
        "paired blocks",
    )
    effects = list(map(mean, by_block.values()))
    gain = mean(effects)
    se = stdev(effects) / sqrt(len(effects))
    radius = critical(len(effects) - 1) * se
    controls = mean(t.loss(c) for t in data)
    margin = controls - mean(t.floor() for t in data)
    best_value, best = rank(data, CONTROL)[0]
    plant_gains, net = [], []
    for i in (0, 1):
        seq = change(plants[i], m, c)
        require(len(seq) == 160, "plant size")
        plant_gains.append(mean(seq))
        net.append(sum((x <= -1) - (x >= 1) for x in seq))
    cheap = min(mean(change(data, m, a)) for a in CHEAP)
    prior = min(mean(change(row, m, a)) for a in CHEAP for row in priors.values())
    default = mean(change(data, m, "T16"))
    advance = (
        gain > radius
        and gain >= 0.03 * controls
        and min(plant_gains) >= 0
        and max(net) <= 1
        and cheap > 0
        and prior >= -0.05
        and default >= 0
    )
    d = change(data, m, c)
    return (
        len(by_block),
        len(d),
        controls,
        controls - gain,
        margin,
        gain,
        se,
        gain - radius,
        gain + radius,
        min(d),
        sum(x < 0 for x in d),
        sum(x <= -1 for x in d),
        sum(x >= 1 for x in d),
        *plant_gains,
        *net,
        default,
        cheap,
        prior,
        best,
        best_value,
        int(advance),
    )


def contrasts(data, m, c):
    strata = defaultdict(list)
    for t in data:
        strata[t.case.delay, t.case.prior, t.case.critic].append(t)
    for flags, row in sorted(strata.items()):
        d = change(row, m, c)
        yield (
            *flags,
            len(row),
            mean(t.loss(c) for t in row),
            mean(t.loss(m) for t in row),
            mean(d),
            min(d),
            max(d),
            sum(x < 0 for x in d),
            sum(x <= -1 for x in d),
            sum(x >= 1 for x in d),
            *(mean(change(row, m, a)) for a in ("T16", *CHEAP)),
        )


def export(panels, headers):
    chosen, choices = pick(panels["development"])
    quality_rows, cost_rows, paths, survival, tests, contrast = [], [], [], [], [], []
    shifts = []
    for stage, rows in panels.items():
        for (b, noise), data in sorted(groups(rows).items()):
            for m in sorted(data[0].plays):
                key = (stage, b, noise, m, len(data))
                quality_rows.append((*key, *quality(data, m)))
                cost_rows.append((*key, *costs(data, m)))
                if m in PARTICLE:
                    paths.append((*key, *particle(data, m)))
                elif m.removeprefix("Fresh") in INNER:
                    survival.extend((*key, *item) for item in ancestry(data, m))
                    shifts.extend((*key, *item) for item in horizon(data, m))
            if stage == "validation":
                control = chosen[b, "Control"]
                for group in ("Particle", "Two"):
                    m = chosen[b, group]
                    key = (b, group, m, control)
                    if not noise:
                        tests.append((*key, *primary(data, m, control)))
                    contrast.extend(
                        (*key, noise, *item) for item in contrasts(data, m, control)
                    )
    report = {"choices.tsv": choices}
    keys = "stage budget noise method cases "
    compare = "budget family method control "
    run = "stage first stop system arch python cpu_ns worker_ns elapsed_ns rss_kib worker_kib"
    for name, columns, items in (
        (
            "quality",
            keys + "return regret loss worst hits floor missing choice tried",
            quality_rows,
        ),
        (
            "cost",
            keys
            + "language steps rows actions innovations root_outcomes uniforms parents depth mean_depth timed ns steps_per_s decisions_per_s",
            cost_rows,
        ),
        (
            "paths",
            keys + "particles rounds roots distinct fraction ess merged_ess",
            paths,
        ),
        (
            "ancestry",
            keys
            + "round arms best_active ess4 ess8 distinct4 distinct8 live4 live8 lost4 lost8",
            survival,
        ),
        (
            "horizon",
            keys
            + "critic roots stale shifted_stale loss early shifted early_flip shifted_flip",
            shifts,
        ),
        (
            "primary",
            compare
            + "blocks cases control_loss loss margin gain se lower upper worst worse severe_down severe_up immediate delay net_immediate net_delay vs_default vs_cheap vs_prior best best_loss advance",
            tests,
        ),
        (
            "contrast",
            compare
            + "noise delay prior critic cases control_loss loss gain worst best worse severe_down severe_up vs_default vs_mean vs_one",
            contrast,
        ),
        ("runs", run, [[h[k] for k in run.split()] for h in headers]),
    ):
        report[name + ".tsv"] = tsv(columns, items)
    return report
