"""Preserve the crossed clock tests and separate local gains from the joint decision."""

import json
from collections import namedtuple
from fractions import Fraction
from itertools import product

import panels as p
from crossover import results as prior

eligible, tree_bytes = prior.eligible, prior.tree_bytes
Check = namedtuple("Check", prior.HEADERS["checks"])
PROBES = ("ab", "ba")
FIELDS = ("action", "visits", "value", "improved", "policy_value", "qvalues")
WIDTHS = (2, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33)
MODES = [
    "default",
    "tie",
    "noise",
    "trace",
    "adaptive",
    "uct",
    "puct",
    "chance",
    "delay",
    "range",
    "interior",
    "bandit",
    "cap4",
    "cap2",
]


def probe(raw):
    """Rebuild the canonical transcript, including every nonzero field count."""
    limits = {}
    counts = {}
    totals = [0] * len(FIELDS)
    for w, mode, single in product(WIDTHS, MODES, ("false", "true")):
        for i, width in enumerate((1, w, 2, w, 2, 2 * w)):
            size = 21 * width
            key = f"cross {w} {mode} f32={single} {FIELDS[i]}"
            limits[key] = (single, i, size)
            totals[i] += size
    transcript = raw.decode("ascii").splitlines()
    for line in transcript[:-2]:
        key, _, number = line.rpartition(" ")
        p.require(key in limits and key not in counts, "unexpected probe field")
        counts[key] = int(number)
        p.require(0 < counts[key] <= limits[key][2], "probe field count")
    lines = []
    changes = [0] * len(FIELDS)
    rows = {}
    for key, (single, i, size) in limits.items():
        pair = ("f32" if single == "true" else "f64", FIELDS[i])
        row = rows.setdefault(pair, [0, 0])
        row[0] += size
        if key in counts:
            lines.append(f"{key} {counts[key]}")
            changes[i] += counts[key]
            row[1] += counts[key]
    cases = len(WIDTHS) * len(MODES) * 2
    lines.append(
        f"arms agree on {cases} cases, {totals[0]} roots. Fields {json.dumps(FIELDS)} totals {totals}"
    )
    lines.append(f"CPU vs CUDA bit differences {changes}")
    p.require(("\n".join(lines) + "\n").encode() == raw, "probe report or totals")
    return [(*key, *values) for key, values in rows.items()]


def decisions(checks):
    p.require(
        len(checks) == 24 and {r[:5] for r in checks} == set(p.configurations("games")),
        "configuration count",
    )
    pairs, detailed = {}, []
    cases = [Check(*row) for row in checks]
    for row in cases:
        clear = not row.control_flag
        gain = int(clear and row.safe and row.eligible and row.accelerated)
        detailed.append((*row, int(clear), gain))
        if row.eligible:
            key = row.layout, row.width, row.roots, row.mode
            pairs.setdefault(key, {})[row.budget] = gain
    p.require(
        len(pairs) == 9 and all(set(v) == {32, 128} for v in pairs.values()),
        "budget pairs",
    )
    local = [
        (*key, passed[32], passed[128], int(all(passed.values())))
        for key, passed in pairs.items()
    ]
    wins = {
        (layout, n) for layout, _, n, mode, _, _, ok in local if mode == "T16" and ok
    }
    common = sum(all((task, n) in wins for task in p.PLAYERS) for n in (1, 64, 1024))
    flags = sum(row.control_flag for row in cases)
    unsafe = sum(not row.safe for row in cases)
    decision = (
        len(cases) * len(p.PANELS) * len(p.ARMS),
        len(cases),
        sum(row.eligible for row in cases),
        sum(row.accelerated for row in cases),
        flags,
        unsafe,
        sum(row.slowdown for row in cases),
        sum(row[-1] for row in detailed),
        sum(row[-1] for row in local),
        common,
        sum(row.warning for row in cases),
        sum(row.panel_warnings for row in cases),
        int(not flags and not unsafe and common > 0),
    )
    return detailed, local, decision


def table(header, rows):
    columns = header.split()
    data = ["\t".join(columns)]
    for row in rows:
        p.require(len(row) == len(columns), "summary width")
        data.append(
            "\t".join(
                format(x, ".10g") if isinstance(x, float) else str(x) for x in row
            )
        )
    return ("\n".join(data) + "\n").encode("ascii")


def process_rows(runs, qualified):
    """Sum the 32 measured calls at each position for every case in each process."""
    metric = dict(zip(p.ARMS, "FRUV", strict=True))
    rows = []
    for config in p.configurations("games"):
        for (panel, arm), run in runs.items():
            blocks = run[config].blocks
            p.require(len(blocks) == 8, "process blocks")
            x, y = (sum(block[i] for block in blocks) for i in range(2))
            ratio = Fraction(x, y) if arm == "ba" else Fraction(y, x)
            warning = not eligible(config) and abs(ratio - 1) > Fraction(2, 100)
            opposite = config in qualified and arm in ("ab", "ba") and ratio > 1
            rows.append(
                (
                    *config,
                    panel,
                    arm,
                    x,
                    y,
                    metric[arm],
                    float(ratio),
                    int(warning),
                    int(opposite),
                )
            )
    return rows


def analyze(keys, payload, transcript):
    jobs = p.cells(keys)
    p.require(list(payload) == list(jobs), "job order")
    runs = {
        (panel, arm): prior.parse(family, panel, request, payload[family, panel, arm])
        for (family, panel, arm), request in jobs.items()
    }
    rows = {name: [] for name in ("ratios", "clocks", "setup", "checks")}
    for config in p.configurations("games"):
        prior.summarize(rows, config, {key: run[config] for key, run in runs.items()})
    details, local, decision = decisions(rows.pop("checks"))
    tables = {name + ".tsv": prior.table(name, data) for name, data in rows.items()}
    processes = process_rows(runs, {row[:5] for row in details if row[-1]})
    tables["process.tsv"] = table(
        prior.SHAPE
        + " panel pair x_total_ns y_total_ns metric ratio bypass_warning opposite_warning",
        processes,
    )
    tables["checks.tsv"] = table(
        prior.HEADERS["checks"] + " attributable qualified", details
    )
    tables["local.tsv"] = table("layout width roots mode b32 b128 qualified", local)
    tables["decision.tsv"] = table(
        "cases rows eligible faster controls unsafe slow qualified local matched warnings panel_warnings bypass_warnings opposite_warnings advance",
        [
            (
                *decision[:-1],
                sum(row[-2] for row in processes),
                sum(row[-1] for row in processes),
                decision[-1],
            )
        ],
    )
    tables["probe.tsv"] = table(
        "precision field entries cpu_cuda_differences", probe(transcript)
    )
    return tables
