"""Independent verification of the Stations neural scheduling experiment.

Use Python 3.11+ and the standard library. From this directory run

    python3 -BS capture.py cells | python3 -BS oracle.py - WEIGHTS LOG --samples 0

LOG can be a gzip stream in a file ending in .gz. The input and output records contain both panels. Use --quick for the three development shapes with one measured pair. --samples limits full search replays per cell. All root and successor predictions, Q rows, recorded actions, clocks, and outcomes are checked at any setting. The device buffer checks themselves happen during collection.

One and its variants always score 32 actions per root. Their two budget rows repeat the same workload within a panel in different clock orders. Keep them separate when interpreting the four planned contrasts.
"""

import argparse
import gzip
import hashlib
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby, product
from math import comb, isfinite
from pathlib import Path
from statistics import median
from struct import Struct

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from waves import oracle as ref

require = ref.require
PARAMETERS = 12545
STATES = 8193
SHA256 = "58f985dab57f0dfba0292f2262b820323d9d66a93d3dcf3369d869497067ef27"
GPU = [
    "credit",
    "depth",
    "tree",
    "unique",
    "table",
    "cached",
    "one",
    "lookup",
    "t16",
    "t4",
    "f4",
    "f8",
    "successors",
    "refill",
]
HOST = ["K", "One", "T16", "T4", "F4", "F8", "old", "prior", "DP"]
CPU_INDEX = [0] * 6 + [1, 1, 2, 3, 4, 5, 1, 1]
CONTRASTS = [(2, 0), (2, 1), (3, 2), (12, 6)]
HIDDEN = Struct("<128f")
OUTPUT = Struct("<f")


class Model:
    """Round every hidden update once, including the product with its addend."""

    def __init__(self, data):
        require(len(data) == PARAMETERS * 4, "model size")
        w = Struct(f"<{PARAMETERS}f").unpack(data)
        require(all(map(isfinite, w)), "model parameter")
        self.first = [w[i : i + 128] for i in range(0, 12288, 128)]
        self.bias = w[12288:12416]
        self.head = w[12416:-1]
        self.output = w[-1]
        # For this checkpoint every first-layer weight and bias belongs to 2^-39 Z. Inputs belong to 2^-7 Z. Each exact sum is on 2^-46 Z since rounding a point of this lattice to f32 preserves the lattice. Each partial sum stays below 64 even with 96 rounding errors of at most 2^-18. Thus both product and unrounded sum fit in binary64.
        require(
            all((v * 2**39).is_integer() for v in w[:12416])
            and all(
                abs(b) + 4 * sum(map(abs, column)) < 60
                for b, column in zip(self.bias, zip(*self.first), strict=True)
            ),
            "checkpoint outside exact FMA range",
        )

    def __call__(self, row):
        require(
            len(row) == 96
            and all(abs(v) <= 4 and float(v * 128).is_integer() for v in row),
            "feature range",
        )
        h = self.bias
        for x, weights in zip(row, self.first):
            if x:
                h = HIDDEN.unpack(HIDDEN.pack(*[v + x * a for v, a in zip(h, weights)]))
        out = self.output
        for v, a in zip(h, self.head):
            if v > 0:
                out += v * a
        return OUTPUT.unpack(OUTPUT.pack(out))[0]


def features(game, state):
    """Derive relative action columns from the independent integer game."""
    t, _, here = state
    order = [
        8 * ((here // 8 + y) % 4) + (here % 8 + x) % 8
        for y in range(4)
        for x in range(8)
    ]
    gains = [r for r, _ in game.row(state)[0]]
    turns = [game.tiles[i * 32 : (i + 1) * 32] for i in range(t, t + 8)]
    inputs = [gains[a] / 16 for a in order]
    inputs += [(turns[1][a] - 7.5) / 8 if turns[1] else 0 for a in order]
    inputs += [r / 8 for r in sorted(gains, reverse=True)[:8]]
    inputs += [int(bool(turn)) for turn in turns]
    inputs += [(sum(turn) - 240) / 128 if turn else 0 for turn in turns]
    inputs += [(sum(v >= 12 for v in turn) - 8) / 8 if turn else 0 for turn in turns]
    return inputs


class Neural:
    """Keep the integer DP independent of every neural estimate. Use ticks for search."""

    sign = 1
    w = 32

    def __init__(self, model, seed):
        self.raw = ref.Game(32, seed)
        self.model = model
        self.rows = {None: self.raw.row(None)}

    def row(self, pos):
        if pos not in self.rows:
            moves, weights, _ = self.raw.row(pos)
            self.rows[pos] = moves, weights, self.model(features(self.raw, pos)) * 32
        return self.rows[pos]


class Requests:
    """Use the old predictor for a second backup over the same prior-only tree."""

    sign = 1
    w = 32

    def __init__(self, game):
        self.game = game
        self.seen = set()

    def row(self, pos):
        self.seen.add(pos)
        return self.game.row(pos)


def starts(seed):
    rng = ref.words(seed + 0xF83102DC00000000)
    pool = list(range(1024))
    while pool:
        j = ref.index(rng, len(pool))
        pool[j], pool[-1] = pool[-1], pool[j]
        yield pool.pop(), next(rng) & ref.MASK


def first(row):
    return row.index(max(row))


def checked_row(game, requests, levels, cell, lane, start, fields, replay):
    i, key = start
    loc = (cell.key, lane)
    require(tuple(map(int, fields[:3])) == (lane, i, key), *loc, "root draw")
    q, labels, counts, policy, prediction, value, estimates = fields[3:]
    q, labels, counts = map(ref.vector, (q, labels, counts))
    policy, estimates = (ref.vector(v, float) for v in (policy, estimates))
    prediction, value = float(prediction), float(value)
    require(
        q == list(game.raw.q[i])
        and len(labels) == 8
        and all(0 <= label < 32 for label in labels),
        *loc,
        "exact Q or action",
    )
    state = (0, *game.raw.pairs[i])
    moves, prior, predicted = game.row(state)
    scores = [(r + game.row(child)[2]) / 32 for r, child in moves]
    require(prediction == predicted / 32 and scores == estimates, *loc, "MLP")
    require(
        len(policy) == 32
        and all(isfinite(p) and p >= 0 for p in policy)
        and abs(sum(policy) - 1) <= 1e-11
        and isfinite(value),
        *loc,
        "policy or value",
    )
    old, _, pad = ref.recursive(requests, state, key, cell.budget, levels, True)
    require(
        pad == 0
        and counts == old["counts"]
        and all((m > 0) == (p > 0) for m, p in zip(counts, policy)),
        *loc,
        "credits",
    )
    require(
        labels[:2] == [first(policy), first(estimates)]
        and labels[6:] == [first(old["policy"]), first(prior)],
        *loc,
        "host decision",
    )
    error = 0.0
    if replay:
        k, _, _ = ref.recursive(game, state, key, cell.budget, Counter(), True)
        error = max(
            abs(k["value"] - value), *(abs(x - y) for x, y in zip(k["policy"], policy))
        )
        require(error <= 1e-10, *loc, "backup", error)
        require(labels[0] == first(k["policy"]), *loc, "independent K decision")
        for col, rule in enumerate(("T16", "T4"), 2):
            require(
                labels[col] == ref.halving(game, state, cell.budget, rule), *loc, rule
            )
        for col, h in enumerate((4, 8), 4):
            require(
                labels[col] == ref.flat(game, state, key, cell.budget, h),
                *loc,
                "Flat",
                h,
            )
    return q, labels + [first(q)], policy, scores, prediction, error


def paired_clocks(cell, records, key, groups, shifted):
    # All recorded runs use an order specific to the shape. Earlier pilot records omit both the offset and the startup row.
    offset = (cell.budget << 44) + (cell.lanes << 32) if shifted else 0
    rng = ref.words(key + 0xE834B2EE00000000 + offset)
    order = list(range(16))
    require(len(records) == 32 * (groups + 1), cell.key, "clock count")
    pairs = []
    for g in range(groups + 1):
        for i in reversed(range(1, 16)):
            j = ref.index(rng, i + 1)
            order[i], order[j] = order[j], order[i]
        pair = [0] * 16
        for turn, methods in enumerate((order, reversed(order))):
            for j, method in enumerate(methods):
                *head, ns = map(int, records[32 * g + 16 * turn + j])
                require(
                    head == [g, turn, j, method] and ns > 0,
                    cell.key,
                    "clock",
                    g,
                    turn,
                    j,
                )
                pair[method] += ns
        if g:
            pairs.append(pair)
    return pairs


def height(raw, budget):
    # Ties award every tied move the largest weight in its rank group, so 89 is the smallest possible sum. Stop once a row reaches that lower bound.
    denominator = 1024
    for pos in product(range(8), range(32), range(32)):
        denominator = min(denominator, sum(raw.row(pos)[1]))
        if denominator == 89:
            break
    size = budget + 1
    depth = 0
    while size > 1:
        size = ((size - 1) * 32 + denominator - 1) // denominator
        depth += 1
    require(depth < 8, "unverified reachability of the sink")
    return depth


def sizes(b, n):
    slots = n * (b + 1)
    network = 4 * (STATES * 96 + PARAMETERS)
    # K has 36 bytes per node and a 12-byte actor and estimate slot per prediction. Add two independent state buffers, marks, inputs, and outputs.
    recursive = network + STATES * (32 * 16 + 28) + 48 * slots + 284 * n
    one = network + STATES * (32 * 12 + 20) + 264 * n
    memory = ref.payload(32, b, n)
    trees = [memory[k][2] for k in ("T16", "C")]
    flat = [sum(memory[k][1:]) for k in ("F4", "F8")]
    return [recursive, one, *trees, *flat]


def setup(cell, raw, rows):
    _, b, n = cell.shape
    depth = height(raw, b)
    (entry,) = rows["setup"]
    seed, budget, batch, h, build, solve, storage, edges, x, cache = map(int, entry)
    require(
        (seed, budget, batch, h, storage, edges)
        == (cell.seed, b, n, depth, STATES * 4 + 1024 * 32 * 8, 8192 * 32)
        and min(build, solve, x, cache) > 0,
        cell.key,
        "setup",
    )
    (workspace,) = rows["workspace"]
    *payload, launches, init, prep = map(int, workspace)
    require(
        payload == sizes(b, n) and launches == 3 and min(init, prep) > 0,
        cell.key,
        "workspace",
    )
    trials = []
    require(len(rows["cpu"]) == 4, cell.key, "CPU repeats")
    for j, entry in enumerate(rows["cpu"]):
        k, *elapsed = map(int, entry)
        require(
            k == j and len(elapsed) == 10 and min(elapsed) >= 0, cell.key, "CPU clock"
        )
        if j:
            trials.append(elapsed)
    print("H", cell.key, *map(median, zip(*trials)))
    return depth


def errors(cell, rows, depth):
    launches = [cell.budget + 3, depth + 3, 3, 3, 3, 2, 1, 1, 2, 2]
    checks = {}
    for i, calls, values in zip(
        (*range(8), 12, 13), launches, rows["error"], strict=True
    ):
        method, count, x, node, out = values
        actual = tuple(map(float, (x, node, out)))
        limits = (1e-6, 1e-5, 1e-4) if i < 6 else (1e-6, 0, 0)
        require(
            int(method) == i
            and int(count) == calls
            and all(0 <= a <= limit for a, limit in zip(actual, limits)),
            cell.key,
            "device error",
            i,
        )
        checks[i] = actual
    return checks


def controls(cell, rows):
    answers, reported = [], []
    for j, (method, count, raw) in enumerate(rows["answer"]):
        actions = ref.vector(raw)
        require(
            int(method) == j
            and len(actions) == cell.lanes
            and all(0 <= i < 32 for i in actions),
            cell.key,
            "GPU actions",
            j,
        )
        answers.append(actions)
        reported.append(int(count))
    require(len(answers) == len(GPU), cell.key, "number of methods")
    return answers, reported


@dataclass
class Result:
    pairs: list
    q: list
    host: list
    gpu: list
    flips: list
    evaluations: list
    checks: dict
    forecast: list
    depth: int


def verify(game, cell, records, samples, groups):
    key, n, b = cell.key, cell.lanes, cell.budget
    depth = setup(cell, game.raw, records)
    checked = errors(cell, records, depth)
    gpu, reported = controls(cell, records)
    start = starts(cell.seed)
    pairs = paired_clocks(
        cell, records["clock"], next(starts(cell.seed))[1], groups, "startup" in records
    )
    count = n if samples == 0 else min(samples, n)
    subset = {i * (n - 1) // max(count - 1, 1) for i in range(count)}
    requests = Requests(game.raw)
    levels = Counter()
    successors = set()
    truth, host, forecast = [], [], []
    flips = [0] * len(GPU)
    max_error = 0.0
    require(len(records["row"]) == n, key, "number of roots")
    for lane, fields in enumerate(records["row"]):
        draw = next(start)
        q, labels, policy, estimates, root, error = checked_row(
            game, requests, levels, cell, lane, draw, fields, lane in subset
        )
        state = (0, *game.raw.pairs[draw[0]])
        moves, _, local = game.raw.row(state)
        successors.update(child for _, child in moves)
        max_error = max(max_error, error)
        forecast.append(
            (
                root * 32 - max(q),
                local - max(q),
                [v * 32 - r for r, v in zip(q, estimates)],
            )
        )
        truth.append(q)
        host.append(labels)
        for j, control in enumerate(CPU_INDEX):
            observed, expected = gpu[j][lane], labels[control]
            if observed != expected:
                flips[j] += 1
                print(
                    "flip",
                    key,
                    lane,
                    GPU[j],
                    expected,
                    observed,
                    q[expected],
                    q[observed],
                    max(q),
                )
                if control in (0, 1):
                    scores = policy if control == 0 else estimates
                    tol = checked[j][2 if control == 0 else 0]
                    gap = scores[expected] - scores[observed]
                    require(
                        tol > 0 and gap <= 2 * tol,
                        key,
                        lane,
                        GPU[j],
                        "flip inconsistent with error",
                        gap,
                        tol,
                    )
    require(reported == flips, key, "GPU flip count")
    require(not any(flips[10:12]), key, "Flat disagreement")
    (layout,) = records["layout"]
    slots, unique, layers, pack, reached = layout
    require(
        (int(slots), int(unique), int(reached))
        == (n * (b + 1), len(requests.seen), len(successors))
        and None not in requests.seen
        and int(pack) > 0
        and max(levels) <= depth
        and ref.vector(layers) == [levels[i] for i in range(depth + 1)],
        key,
        "layout",
    )
    print("checked", key, n, len(subset), max_error, *sizes(b, n))
    # T16, T4, and both Flat controls use values uploaded from the host.
    calls = [n * (b + 1)] * 3 + [
        int(unique),
        8192,
        0,
        32 * n,
        0,
        0,
        0,
        0,
        0,
        int(reached),
        8192,
        8192,
        8192,
    ]
    return Result(
        pairs, truth, list(zip(*host)), gpu, flips, calls, checked, forecast, depth
    )


def comparison(panels, candidate, reference):
    ratios = [
        [Fraction(row[candidate], row[reference]) for row in p.pairs] for p in panels
    ]
    samples = sorted(x for part in ratios for x in part)
    require(list(map(len, ratios)) == [16, 16], "two panels of 16 pairs required")
    changes = sum(
        x != y
        for p in panels
        for x, y in zip(p.gpu[candidate], p.gpu[reference], strict=True)
    )
    host = sum(p.flips[candidate] + p.flips[reference] for p in panels)
    a, b = map(median, ratios)
    lo, hi = samples[6], samples[25]
    win = max(a, b) < 1 and hi < Fraction(9, 10) and changes == host == 0
    return a, b, median(samples), lo, hi, changes, host, int(win)


def quality(panels, i):
    returns, losses, t4, t16, changed = [], [], [], [], []
    for panel in panels:
        picks = (panel.host + panel.gpu)[i]
        host = panel.host[CPU_INDEX[i - len(HOST)]] if i >= len(HOST) else picks
        for q, a, h, b, c in zip(
            panel.q, picks, host, panel.gpu[9], panel.gpu[8], strict=True
        ):
            reward = q[a]
            returns.append(reward)
            losses.append(max(q) - reward)
            t4.append(q[b] - reward)
            t16.append(q[c] - reward)
            if a != h:
                changed.append(q[h] - reward)
    total = len(returns)
    return (
        total,
        losses.count(0),
        sum(returns),
        sum(losses),
        sum(x >= 4 for x in losses),
        max(losses),
        max(0, max(t4)),
        max(0, max(t16)),
        sum(x >= 4 for x in t4),
        sum(x >= 4 for x in t16),
        len(changed),
        max([0, *changed]),
        sum(returns) / total,
        sum(losses) / total,
        losses.count(0) / total,
    )


def report(groups, quick):
    print(
        "quality budget lanes method roots hits return_ticks regret_ticks loss4 worst worst_T4 worst_T16 loss4_T4 loss4_T16 flips worst_flip mean_return mean_regret hit_rate"
    )
    for shape, panels in sorted(groups.items()):
        for i, name in enumerate(HOST + GPU):
            print("Q", *shape, name, *quality(panels, i))
    print("forecast budget lanes method count mae_ticks mse_ticks")
    for shape, panels in sorted(groups.items()):
        records = [r for p in panels for r in p.forecast]
        for label, errors in (
            ("root", [x for x, _, _ in records]),
            ("immediate", [x for _, x, _ in records]),
            ("successor", [v for _, _, row in records for v in row]),
        ):
            print(
                "F",
                *shape,
                label,
                len(errors),
                sum(map(abs, errors)) / len(errors),
                sum(x * x for x in errors) / len(errors),
            )
    print("timing budget lanes method batch_ns model_rows roots_s transitions_s")
    print("payload budget lanes method total_bytes kernels read_bytes")
    print("amortized budget lanes batches method integrated_ns cached_ns")
    for shape, panels in sorted(groups.items()):
        b, n = shape
        times = []
        k_bytes, one_bytes, *_ = sizes(b, n)
        table = ref.payload(32, b, n)
        fixed = [sum(table[name]) for name in ("T16", "C", "F4", "F8")]
        payload = (
            [k_bytes] * 6
            + [one_bytes] * 2
            + fixed
            + [one_bytes, one_bytes, k_bytes, one_bytes]
        )
        depth = sum(p.depth for p in panels) / len(panels)
        kernels = [b + 3, depth + 3, 3, 3, 3, 2, 1, 1, 2, 2, 3, 3, 2, 2, 1, 1]
        for i, name in enumerate(GPU + ["tree_fill", "one_fill"]):
            ns = median(row[i] for p in panels for row in p.pairs) / 2
            times.append(ns)
            evaluations = sum(p.evaluations[i] for p in panels) / len(panels)
            roots = 0 if i >= 14 else n * 1e9 / ns
            work = 32 if i in (6, 7, 12, 13) else b
            print("M", *shape, name, ns, evaluations, roots, work * roots)
            print("B", *shape, name, payload[i], kernels[i], 4 * n if i < 14 else 0)
        for k in (1, 10, 100):
            for j, fill, cache in ((14, 4, 5), (15, 13, 7)):
                print(
                    "A", *shape, k, GPU[fill], times[fill], times[cache] + times[j] / k
                )
    print("device_error budget lanes method estimate node output")
    for shape, panels in sorted(groups.items()):
        for i in panels[0].checks:
            print("E", *shape, GPU[i], *map(max, zip(*(p.checks[i] for p in panels))))
    if quick:
        return
    print(
        "ratio budget lanes candidate reference median_a median_b median lo hi pair_flips host_flips speed"
    )
    for shape, panels in sorted(groups.items()):
        for i, j in CONTRASTS:
            a, b, m, lo, hi, *counts = comparison(panels, i, j)
            print("R", *shape, GPU[i], GPU[j], *map(float, (a, b, m, lo, hi)), *counts)
    print("family_bound", 24 * 2 * sum(comb(32, i) for i in range(7)) / 2**32)


def inputs(lines, quick):
    cells = {}
    for line in lines:
        key, *fields = line.split()
        c = ref.Cell(key, *map(int, fields))
        require(
            key not in cells
            and c.width == 32
            and c.lanes in (1, 64, 1024)
            and c.budget in (32, 128)
            and 0 <= c.seed <= ref.MASK
            and not 0x4E4E0000 <= c.seed < 0x4E4E0080,
            key,
            "cell parameters",
        )
        cells[key] = c
    require(cells, "no inputs")
    if not quick:
        require(len(cells) == 12, "expected two complete panels")
        seeds = set()
        for panel in "ab":
            current = set()
            for b, n in product((32, 128), (1, 64, 1024)):
                c = cells.get(f"{panel}-32-{b}-{n}")
                require(
                    c and c.shape == (32, b, n) and c.seed >> 24 == 0x72,
                    panel,
                    b,
                    n,
                    "map",
                )
                current.add(c.seed)
            require(
                len(current) == 1 and current.isdisjoint(seeds), panel, "panel seeds"
            )
            seeds.update(current)
        require([k[0] for k in cells] == list("a" * 6 + "b" * 6), "panel order")
    return cells


def read_log(path, cells, quick):
    rows = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as source:
        for line in source:
            if (
                quick
                and line.startswith("wall=")
                and line.rstrip().endswith("status=0")
            ):
                continue
            tag, key, *data = line.split()
            require(
                tag
                in (
                    "setup",
                    "layout",
                    "startup",
                    "workspace",
                    "cpu",
                    "row",
                    "error",
                    "answer",
                    "clock",
                ),
                key,
                tag,
            )
            if tag == "setup":
                require(
                    key in cells and key not in rows, key, "unknown or repeated cell"
                )
                rows[key] = defaultdict(list)
            require(rows and key == next(reversed(rows)), key, tag, "cell block")
            rows[key][tag].append(data)
    require(list(rows) == list(cells), "missing or reordered cells")
    return rows


def startup(rows, quick):
    # Early development builds omitted this diagnostic. Every production cell records the same process-wide load and its own warm upload.
    if quick and all("startup" not in block for block in rows.values()):
        return None, {}
    weights = set()
    uploads = {}
    for key, block in rows.items():
        raw = block.get("startup", [])
        require(len(raw) == 1, key, "startup count")
        loaded, transfer = map(int, raw[0])
        require(min(loaded, transfer) > 0, key, "startup clocks")
        weights.add(loaded)
        uploads[key] = transfer
    require(len(weights) == 1, "inconsistent process-wide load")
    return weights.pop(), uploads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument(
        "--quick", action="store_true", help="One measured pair per pilot cell"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=16,
        help="Full policy replays per cell, zero for all",
    )
    args = parser.parse_args()
    require(args.samples >= 0, "negative sample count")
    data = args.weights.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SHA256, "unrecognized checkpoint")
    model = Model(data)
    lines = sys.stdin if str(args.cells) == "-" else args.cells.read_text().splitlines()
    cells = inputs(lines, args.quick)
    records = read_log(args.log, cells, args.quick)
    loaded, uploads = startup(records, args.quick)
    if loaded is not None:
        print("weight_load_ns", loaded)
        print("transfer cell upload_ns bytes")
        for key, duration in uploads.items():
            print("S", key, duration, 4 * (STATES * 96 + PARAMETERS))
    print("host_ns cell full each unique online cached K T16 T4 F4 F8")
    print(
        "replay cell roots replayed max_error K_bytes One_bytes T16_tree T4_tree F4_scratch F8_scratch"
    )
    results = {}

    def by_seed(c):
        return c.seed

    for seed, entries in groupby(sorted(cells.values(), key=by_seed), by_seed):
        game = Neural(model, seed)
        for c in entries:
            results[c.key] = verify(
                game, c, records[c.key], args.samples, 1 if args.quick else 16
            )
    groups = defaultdict(list)
    for c in cells.values():
        groups[c.shape[1:]].append(results[c.key])
    if not args.quick:
        for key in "ab":
            for n in (1, 64, 1024):
                a, b = (results[f"{key}-32-{budget}-{n}"] for budget in (32, 128))
                require(
                    a.q == b.q and a.host[1] == b.host[1],
                    key,
                    n,
                    "repeated One workload",
                )
    report(groups, args.quick)


if __name__ == "__main__":
    main()
