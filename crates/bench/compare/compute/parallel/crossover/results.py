"""Check the crossed library roles and combine time blocks without rounding thresholds."""

import math
from dataclasses import dataclass
from fractions import Fraction
from statistics import median

import panels as p

SHAPE = "layout width budget roots mode"
HEADERS = {
    "ratios": SHAPE + " metric panel_a panel_b panel_c panel_d median lower upper",
    "checks": SHAPE
    + " eligible control_flag safe slowdown accelerated max_panel_drift max_stress warning panel_warnings",
    "clocks": SHAPE
    + " pair x_ns y_ns roots_x roots_y visits_x visits_y tree_bytes read_bytes",
    "setup": SHAPE + " pair pack_x pack_y setup_x setup_y reports_x reports_y",
    "decision": "cases rows eligible faster controls unsafe slow matched layouts warnings panel_warnings advance",
}
METRICS = "FRUVPEHIJ"


def table(name, rows):
    fields = HEADERS[name].split()
    data = ["\t".join(fields)]
    for row in rows:
        p.require(len(row) == len(fields), "summary width")
        data.append(
            "\t".join(
                format(x, ".10g") if isinstance(x, float) else str(x) for x in row
            )
        )
    return ("\n".join(data) + "\n").encode("ascii")


def tree_bytes(config):
    layout, w, b, n, mode = config
    precision = 4 if mode == "F16" else 8
    return n * (b + 1) * (4 * (6 + w) + precision * (1 + 3 * p.PLAYERS[layout] + w))


def eligible(config):
    _, w, _, _, mode = config
    return w <= 32 and mode in ("T4", "T16")


@dataclass
class Run:
    setup: tuple
    digests: tuple
    blocks: list


def timings(stream, key, order):
    blocks = []
    for group in range(17):
        times = [0, 0]
        if group % 2:
            repeat_times = [0, 0]
        bit = (order >> group) & 1
        for repeat in range(2):
            for place in range(2):
                fields = next(stream, "").split()
                arm = bit ^ repeat ^ place
                prefix = ["clock", key, str(group), str(repeat), str(place), "AB"[arm]]
                p.require(
                    fields[:-1] == prefix and int(fields[-1]) > 0, "clock or order"
                )
                ns = int(fields[-1])
                times[arm] += ns
                if group and repeat == 1 and place == 0:
                    # The third call in either half follows its own library.
                    repeat_times[arm] = ns
        if group % 2:
            first = times
            start = bit
        elif group:
            p.require(start != bit, "unbalanced block")
            p.require(min(repeat_times) > 0, "missing same-arm call")
            blocks.append((first[0] + times[0], first[1] + times[1], *repeat_times))
    return blocks


def parse(family, panel, request, raw):
    stream = iter(raw.decode("ascii").splitlines())
    runs = {}
    config = {p.name(panel, c): c for c in p.configurations(family)}
    p.require(request.keys() == config.keys(), "request coverage")
    for key, arguments in request.items():
        case = config[key]
        layout, w, _, n, _ = case
        _, _, _, seed, _, order, *extra = arguments
        fields = next(stream, "").split()
        prefix = ["cell", key, *map(str, arguments[:6]), str(p.PLAYERS[layout]), *extra]
        i = len(prefix)
        p.require(fields[:i] == prefix and len(fields) == i + 10, "case identity")
        size, *setup = map(int, fields[i : i + 7])
        p.require(size == tree_bytes(case) and min(setup) > 0, "tree size or startup")
        digests = tuple(fields[i + 7 :])
        p.require(
            all(len(d) == 16 and f"{int(d, 16):016x}" == d for d in digests)
            and digests[0] == p.roots(w, n, seed),
            "output or root digest",
        )
        runs[case] = Run(tuple(setup), digests, timings(stream, key, order))
    p.require(next(stream, None) is None, "trailing records")
    return runs


def metrics(ab, ba, aa, bb):
    """The first four columns are ratios. Store exact squares for the last three."""
    f, r = ab, 1 / ba
    effect = f * r
    stress = max(
        f * f,
        r * r,
        effect * aa * aa,
        effect / aa / aa,
        effect * bb * bb,
        effect / bb / bb,
    )
    return f, r, aa, bb, f / r, effect, stress


def observations(runs):
    data = {k: [] for k in METRICS}
    for panel in p.PANELS:
        group = [runs[panel, a] for a in p.ARMS]
        p.require(len({r.digests for r in group}) == 1, "changed report")
        series = [[] for _ in METRICS]
        for block in zip(*(r.blocks for r in group), strict=True):
            ab, ba, aa, bb = block
            m = metrics(*(Fraction(v[1], v[0]) for v in (ab, ba, aa, bb)))
            m += (Fraction(ab[3], ab[2]), Fraction(ba[2], ba[3]))
            for dest, value in zip(series, m, strict=True):
                dest.append(value)
        for target, values in zip(data.values(), series, strict=True):
            p.require(len(values) == 8, "block count")
            target.append(values)
    return data


@dataclass
class Bounds:
    panels: list
    center: float | Fraction
    lower: Fraction
    upper: Fraction
    peak: Fraction
    middles: list

    def roots_below(self, cutoff):
        # sqrt(a) + sqrt(b) < 2t exactly when the difference is positive and its square exceeds 4ab.
        for a, b in self.middles:
            diff = 4 * cutoff * cutoff - a - b
            if diff <= 0 or diff * diff <= 4 * a * b:
                return False
        return True

    def row(self, squared):
        convert = math.sqrt if squared else float
        return (
            *map(float, self.panels),
            float(self.center),
            convert(self.lower),
            convert(self.upper),
        )


def bounds(series, squared):
    # Order statistics commute with squaring positive ratios. Even medians use the two original ratios.
    def center(row):
        return median(map(math.sqrt, row)) if squared else median(row)

    pool = sorted(value for s in series for value in s)
    p.require(len(pool) == 32 and min(pool) > 0, "incomplete series")
    return Bounds(
        [center(s) for s in series],
        center(pool),
        pool[5],
        pool[26],
        pool[-1],
        [sorted(s)[3:5] for s in series],
    )


def checks(config, intervals):
    lo, hi = Fraction(95, 100), Fraction(105, 100)
    controls = [intervals[k] for k in "UV"]
    orders = [intervals[k] for k in "FR"]
    drift = max(abs(m - 1) for v in controls for m in v.panels)
    warning = drift > Fraction(2, 100)
    flag = drift > Fraction(5, 100) or any(
        x.lower < lo or x.upper > hi or abs(x.center - 1) > Fraction(2, 100)
        for x in controls
    )
    safe = all(x.upper < hi and max(x.panels) < hi for x in orders)
    slow = any(x.lower > hi and min(x.panels) > 1 for x in orders)
    active = eligible(config)
    faster = (
        active
        and intervals["H"].upper < lo * lo
        and intervals["H"].roots_below(lo)
        and all(max(x.panels) < 1 for x in orders)
        and all(intervals[k].center < lo for k in "IJ")
    )
    return (
        *config,
        int(active),
        int(flag),
        int(safe),
        int(slow),
        int(faster),
        float(drift),
        math.sqrt(intervals["H"].peak),
        int(warning),
        sum(abs(m - 1) > Fraction(2, 100) for v in controls for m in v.panels),
    )


def decision(rows):
    expected = {c for f in p.FAMILIES for c in p.configurations(f)}
    p.require(
        len(rows) == 48 and {r[:5] for r in rows} == expected, "configuration count"
    )
    active, flags, safe, slow, fast = (sum(r[i] for r in rows) for i in range(5, 10))
    wins = {r[:5] for r in rows if r[9]}
    games = {"tag", "stations"}
    matched = {
        l
        for l, w, b, n, m in wins
        if l in games and b == 32 and (l, w, 128, n, m) in wins
    }
    layouts = {r[0] for r in wins} - games
    advance = int(
        not flags and safe == len(rows) and matched == games and len(layouts) == 4
    )
    return (
        len(rows) * 16,
        len(rows),
        active,
        fast,
        flags,
        len(rows) - safe,
        slow,
        len(matched),
        len(layouts),
        sum(r[-2] for r in rows),
        sum(r[-1] for r in rows),
        advance,
    )


def summarize(rows, config, runs):
    _, _, budget, n, _ = config
    data = observations(runs)
    intervals = {}
    for k in METRICS:
        squared = k in "PEH"
        intervals[k] = bounds(data[k], squared)
        rows["ratios"].append((*config, k, *intervals[k].row(squared)))
    rows["checks"].append(checks(config, intervals))
    for arm in p.ARMS:
        group = [runs[panel, arm] for panel in p.PANELS]
        setup = [median(field) for field in zip(*(r.setup for r in group), strict=True)]
        rows["setup"].append((*config, arm, *setup))
        x, y = (median(b[i] for r in group for b in r.blocks) / 4 for i in range(2))
        rows["clocks"].append(
            (
                *config,
                arm,
                x,
                y,
                n * 1e9 / x,
                n * 1e9 / y,
                n * budget * 1e9 / x,
                n * budget * 1e9 / y,
                tree_bytes(config),
                n * 4,
            )
        )


def analyze(keys, payload):
    jobs = p.cells(keys)
    p.require(list(payload) == list(jobs), "job order")
    runs = {job: parse(*job[:2], jobs[job], payload[job]) for job in jobs}
    rows = {k: [] for k in HEADERS}
    for family in p.FAMILIES:
        for case in p.configurations(family):
            pool = {
                (panel, arm): records[case]
                for (f, panel, arm), records in runs.items()
                if f == family
            }
            summarize(rows, case, pool)
    rows["decision"].append(decision(rows["checks"]))
    return {name + ".tsv": table(name, data) for name, data in rows.items()}
