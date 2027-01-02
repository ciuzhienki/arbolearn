"""Independently decode paid menu records, errors, and paired CPU clocks.

Run with Python 3 and the directory containing error, clock and clock-arm.
The check uses recorded slot IDs without regenerating the planning stream.
Coordinate errors divide by the full legal width. A negative KL change is an improvement. Block ratios use sums of two elapsed times per method. Zero durations remain in the sums. Warm measurements are outside the comparisons.
Only the standard library is required. Redirect standard output to keep the report.
"""

import argparse
import hashlib
import math
import statistics
import struct
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

METHODS = ("Mean", "Order", "Linear", "Cross", "Roles")
BOUNDS = ((6171993, 45605201), (2270549, 123967790))
POSITIONS = 336
GAMES = 112
DRAWS = 128
BLOCKS = 24
HEADER = struct.Struct("<7Q")
CLOCK = struct.Struct("<2Q")
WORD = struct.Struct("<Q")
ENTRY = struct.Struct("<3Q")
ERROR_FIELDS = (
    "raw",
    "best3",
    "actual3",
    "KL",
    "KL3",
    "support",
    "support3",
    "rounding",
    "rounding_bound",
    "wide",
    "extra3",
    "signed_rounding",
    "rounding_L1",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def mean(items):
    data = list(items)
    return math.fsum(data) / len(data)


def text(number):
    return f"{float(number):.12g}"


def line(label, **items):
    print(label, *(f"{k}={text(v)}" for k, v in items.items()))


def menus(root):
    data = (root / "error/menus").read_bytes()
    require(data == (root / "clock/menus").read_bytes(), "menu mismatch")
    view = memoryview(data)
    p = 0
    tables = []
    while p < len(data):
        n = WORD.unpack_from(view, p)[0]
        p += WORD.size
        require(1 <= n <= 362, "menu width")
        end = p + n * ENTRY.size
        entries = list(ENTRY.iter_unpack(view[p:end]))
        require(len(entries) == n, "short menu")
        for c, x, y in entries:
            require(
                c > 0
                and BOUNDS[0][0] <= x <= BOUNDS[0][1]
                and BOUNDS[1][0] <= y <= BOUNDS[1][1],
                "menu item",
            )
        tables.append(entries)
        p = end
    require(len(tables) == POSITIONS and p == len(data), "menu shape")
    print(
        "Menus",
        len(tables),
        "entries",
        sum(map(len, tables)),
        "SHA256",
        hashlib.sha256(data).hexdigest(),
    )
    return tables


@lru_cache(maxsize=362)
def binary(width):
    return struct.Struct(f"<{width}Q"), struct.Struct(f"<Q{2 * width}d")


class Row(NamedTuple):
    job: int
    index: int
    beta: int
    plan: int
    paid: int
    elapsed: int
    slots: tuple
    times: list
    vectors: list


def read(stream):
    job, index, beta, n, plan, paid, elapsed = HEADER.unpack(stream.read(HEADER.size))
    require(1 <= n <= 362 and index < POSITIONS and beta in (1, 2), "header")
    slot_format, body = binary(n)
    slots = slot_format.unpack(stream.read(slot_format.size))
    require(len(set(slots)) == n, "repeated paid slot")
    times = []
    vectors = []
    for _ in METHODS:
        times.append(CLOCK.unpack(stream.read(CLOCK.size)))
        payload = stream.read(body.size)
        require(len(payload) == body.size, "short vector")
        vectors.append(payload)
    cost = plan + paid + sum(a + b for a, b in times)
    require(elapsed >= cost, "clock nesting")
    return Row(job, index, beta, plan, paid, elapsed, slots, times, vectors)


def read_job(words, j, index, beta, table, stream):
    result = read(stream)
    require(len(words) == 11 and words[:3] == [j, index, beta], "job index")
    require(sorted(words[6:]) == list(range(5)), "method order")
    require((result.job, result.index, result.beta) == (j, index, beta), "record index")
    require(max(result.slots) < len(table), "slot range")
    return result


def kl_step(u, pi, g):
    # Omitted coordinates are exactly zero in both terms.
    z = math.fsum(p * math.expm1(-x) for p, x in zip(u, g, strict=True))
    step = math.log1p(z) + math.fsum(p * x for p, x in zip(pi, g, strict=True))
    require(math.isfinite(step), "nonfinite KL")
    return step


def target(table, beta):
    mass = sum(x[0] for x in table)
    weighted = sum(x[0] * x[beta] for x in table)
    u = [x[0] / mass for x in table]
    pi = [x[0] * x[beta] / weighted for x in table]
    # Subtract the two exact rational probabilities before converting to float.
    dense = [x[0] * (weighted - mass * x[beta]) / (mass * weighted) for x in table]
    return u, pi, dense, math.fsum(z * z for z in dense)


def compression(g, h, wide):
    """Reconstruct the optimal three-slot cost on the exact binary64 lattice."""
    live = [i for i, v in enumerate(g) if v]
    n = len(live)
    active = sum(x != 0 for x in h)
    require(active == min(n, 3), "compressed support")
    if n <= 3:
        require(g == h and wide == 0, "unexpected change below budget")
        return n, active, 0.0, 0.0, 0.0, 0.0, 0.0
    # The 128-bit path criterion uses the span of input significand exponents.
    exps = [max(math.frexp(g[i])[1], -1021) for i in live]
    expected = max(exps) - min(exps) + 53 + (n - 1).bit_length() > 128
    require(wide == int(expected), "integer width")
    exact = [abs(g[i]).as_integer_ratio() for i in live]
    scale = max(den for _, den in exact)
    w = [num * (scale // den) for num, den in exact]
    total = sum(w)
    r = 3
    while True:
        largest = max(w)
        if r * largest < total:
            break
        i = w.index(largest)
        require(g[live[i]] == h[live[i]], "heavy changed")
        w[i] = 0
        total -= largest
        r -= 1
        require(r > 0, "no light slots")

    # With W in integer units the conditional extra squared error equals (W^2/r - sum_i w_i^2) / scale^2 over the remaining entries.
    variance = (total * total - r * sum(x * x for x in w)) / (r * scale * scale)
    den = r * scale
    near = total / den
    a, b = near.as_integer_ratio()
    diff = total * b - a * den
    side = math.nextafter(near, math.inf if diff > 0 else -math.inf) if diff else near
    width = abs(side - near)
    offset = abs(diff) / (den * b)
    rounding = r * offset * (width - offset)
    bound = r * math.ulp(near) ** 2 / 4
    require(variance >= 0 and 0 <= rounding <= bound, "rounding enclosure")

    # There must exist an integer quantile producing all the observed light hits.
    # A nonempty intersection of circular intervals contains a left endpoint.
    hits = []
    pos = 0
    level = None
    balance = 0
    for i, x in zip(live, w, strict=True):
        if not x:
            continue
        if h[i]:
            value = abs(h[i])
            require(
                value in (near, side) and (g[i] > 0) == (h[i] > 0), "light rounding"
            )
            require(level is None or value == level, "inconsistent shared level")
            level = value
            balance += 1 if h[i] > 0 else -1
            hits.append((pos % total, r * x))
        pos += r * x
    require(len(hits) == r and pos == r * total, "light support")
    require(
        any(
            all((rank - left) % total < span for left, span in hits) for rank, _ in hits
        ),
        "infeasible light hits",
    )
    # Signed perturbation and its L1 size on this same sampled support.
    # The preceding rounding term instead averages over both adjacent levels.
    delta = -diff / (den * b) if level == near else math.copysign(width - offset, diff)
    return n, active, variance, rounding, bound, balance * delta, r * abs(delta)


def distance(g, d, rest):
    return rest + math.fsum((x - y) ** 2 for x, y in zip(g, d, strict=True))


def unpack(n, payload):
    _, body = binary(n)
    data = body.unpack(payload)
    wide = data[0]
    g, h = data[1 : n + 1], data[n + 1 :]
    require(
        all(map(math.isfinite, g)) and all(map(math.isfinite, h)), "nonfinite gradient"
    )
    if sum(x != 0 for x in g) <= 3:
        require(
            payload[8 : 8 + 8 * n] == payload[8 + 8 * n :],
            "changed bits without thinning",
        )
    return g, h, wide


def measure(payload, selected):
    n, u, pi, d, rest = selected
    g, h, wide = unpack(n, payload)
    raw = distance(g, d, rest)
    thin = distance(h, d, rest)
    z, k, variance, rounding, bound, signed, absolute = compression(g, h, wide)
    return (
        raw,
        raw + variance,
        thin,
        kl_step(u, pi, g),
        kl_step(u, pi, h),
        z,
        k,
        rounding,
        bound,
        wide,
        variance,
        signed,
        absolute,
    )


def estimates(root, tables):
    """Reduce exactly 128 repeated records at each of 336 positions per beta."""
    result = {}
    paid = defaultdict(list)
    rounding = defaultdict(float)
    width = defaultdict(int)
    plans = set()
    j = 0
    with (
        (root / "error/jobs").open("rb") as jobs,
        (root / "error/records").open("rb") as records,
    ):
        for i, table in enumerate(tables):
            for beta in (1, 2):
                u, pi, dense, base = target(table, beta)
                result[i, beta, "Zero"] = {"raw": base, "KL": 0.0}
                result[i, beta, "Dense"] = {"raw": 0.0, "KL": kl_step(u, pi, dense)}
                rows = defaultdict(list)
                for _ in range(DRAWS):
                    words = list(map(int, jobs.readline().split()))
                    item = read_job(words, j, i, beta, table, records)
                    plans.add(words[3])
                    s = item.slots
                    paid[beta].append(len(s))
                    d = [dense[x] for x in s]
                    rest = base - math.fsum(x * x for x in d)
                    require(rest >= 0, "omitted squared norm")
                    selection = (len(s), [u[x] for x in s], [pi[x] for x in s], d, rest)
                    for m, payload in zip(METHODS, item.vectors, strict=True):
                        sample = measure(payload, selection)
                        rows[m].append(sample)
                        rounding[beta, m] = max(rounding[beta, m], sample[8])
                        width[beta, m] += sample[9]
                    j += 1
                for m, values in rows.items():
                    result[i, beta, m] = dict(
                        zip(ERROR_FIELDS, map(mean, zip(*values)), strict=True)
                    )
        require(not records.read(1) and not jobs.read(1), "extra error jobs or records")
    require(len(plans) == j, "repeated planning seed")
    print("Error jobs", j, "distinct planning seeds", len(plans))
    for beta in (1, 2):
        counts = paid[beta]
        print("Beta", beta)
        line(
            "paid slots",
            total=sum(counts),
            average=mean(counts),
            minimum=min(counts),
            maximum=max(counts),
        )
        # Payloads include u64 counts and multipliers, slot mapping, total u128,
        # K or initial index, two bounds, and four Stop pairs on the Mean path.
        line(
            "logical bytes per request with slot mapping",
            Order=40 + 32 * mean(counts),
            Mean=104 + 32 * mean(counts),
        )
        for m in METHODS:
            line(m, maximum_rounding_bound=rounding[beta, m], wide_calls=width[beta, m])
    return result


def summarize_errors(tables, est):
    groups = [
        [48 * g + j + 16 * phase for phase in range(3)]
        for g in range(7)
        for j in range(16)
    ]
    require(
        sorted(i for group in groups for i in group) == list(range(POSITIONS)),
        "game grouping",
    )
    signal = []
    for beta in (1, 2):
        print("Estimator statistics beta", beta)
        for m in (*METHODS, "Zero", "Dense"):
            rows = [est[i, beta, m] for i in range(POSITIONS)]
            line(m, **{k: mean(row[k] for row in rows) for k in rows[0]})
        for mode in ("coordinate", "squared_L2"):
            scale = [len(t) if mode == "coordinate" else 1 for t in tables]
            for field in ("raw", "best3", "actual3"):
                games = []
                positions = []
                for m in ("Mean", "Order"):
                    v = [est[i, beta, m][field] / scale[i] for i in range(POSITIONS)]
                    positions.append(v)
                    games.append([mean(v[i] for i in group) for group in groups])
                ratios = [o / a for a, o in zip(*games, strict=True)]
                per_position = [o / a for a, o in zip(*positions, strict=True)]
                seq = sorted(ratios)
                if mode == "coordinate" and field != "actual3" and seq[69] < 0.98:
                    signal.append((beta, field))
                print(mode, field)
                line(
                    "Order/Mean",
                    mean_loss=mean(games[0]),
                    order_loss=mean(games[1]),
                    aggregate=mean(games[1]) / mean(games[0]),
                    median=statistics.median(seq),
                    rank43=seq[42],
                    rank70=seq[69],
                    mean_ratios=mean(seq),
                    increased=sum(r > 1 for r in seq),
                    above_1_1=sum(r > 1.1 for r in seq),
                    fraction_above_1_1=sum(r > 1.1 for r in seq) / GAMES,
                    maximum=seq[-1],
                    game=ratios.index(seq[-1]),
                    position_above_1_1=sum(v > 1.1 for v in per_position),
                    worst_position=max(per_position),
                    position=per_position.index(max(per_position)),
                )
        for field in ("KL", "KL3"):
            gaps = [
                est[i, beta, "Order"][field] - est[i, beta, "Mean"][field]
                for i in range(POSITIONS)
            ]
            grouped = [mean(gaps[i] for i in group) for group in groups]
            seq = sorted(grouped)
            line(
                field + " Order minus Mean",
                average=mean(seq),
                median=statistics.median(seq),
                rank43=seq[42],
                rank70=seq[69],
                positive=sum(v > 0 for v in seq),
                maximum=seq[-1],
            )
    print("Primary coordinate intervals ending below 0.98", signal)
    print(
        "Four interval binomial union bound under independent games",
        8 * sum(math.comb(112, i) for i in range(43)) / 2**112,
    )


COSTS = (
    "gradient",
    "compression",
    "plan_paid_gradient",
    "plan_paid_gradient_thin",
    "gradient_thin",
)


class Clocks:
    def __init__(self, name):
        self.name = name
        self.zero = Counter()
        self.calls = Counter()
        self.nanos = Counter()
        self.work = Counter()
        self.warm = 0
        self.zero_records = 0

    def add(self, item, block):
        if block < 0:
            self.warm += item.elapsed
            return
        b = item.beta
        self.calls[b, block] += 1
        self.zero_records += any(not g or not t for g, t in item.times)
        self.work[b] += len(item.slots)
        self.nanos[b, block, "plan"] += item.plan
        self.nanos[b, block, "paid"] += item.paid
        self.nanos[b, block, "elapsed"] += item.elapsed
        for m, (grad, thin) in zip(METHODS, item.times, strict=True):
            if grad == 0:
                self.zero[b, m, "gradient"] += 1
            if thin == 0:
                self.zero[b, m, "compression"] += 1
            self.nanos[b, block, m, "gradient"] += grad
            self.nanos[b, block, m, "compression"] += thin

    def summarize(self):
        print(
            "Host",
            self.name,
            "two warm elapsed ns",
            self.warm,
            "jobs with zero readings",
            self.zero_records,
            "zero durations",
            dict(self.zero),
        )
        gates = {}
        for label, betas in (("1", (1,)), ("2", (2,)), ("both", (1, 2))):

            def by_block(j, *keys, betas=betas):
                return sum(self.nanos[(b, j) + keys] for b in betas)

            print("Clock beta", label)
            count = len(betas) * POSITIONS * BLOCKS
            samples = defaultdict(list)
            for j in range(BLOCKS):
                require(
                    all(self.calls[b, j] == POSITIONS for b in betas),
                    "incomplete clock block",
                )
                common = by_block(j, "plan") + by_block(j, "paid")
                for m in METHODS:
                    g = by_block(j, m, "gradient")
                    t = by_block(j, m, "compression")
                    for key, ns in zip(
                        COSTS, (g, t, common + g, common + g + t, g + t), strict=True
                    ):
                        samples[m, key].append(ns)
            line(
                "per position",
                plan_ns=sum(by_block(j, "plan") for j in range(BLOCKS)) / count,
                paid_ns=sum(by_block(j, "paid") for j in range(BLOCKS)) / count,
                elapsed_ns=sum(by_block(j, "elapsed") for j in range(BLOCKS)) / count,
                slots=sum(self.work[b] for b in betas) / count,
            )
            for m in METHODS:
                line(m + " ns", **{key: sum(samples[m, key]) / count for key in COSTS})
            for key in COSTS:
                a, o = (samples[m, key] for m in ("Mean", "Order"))
                paired = [
                    Fraction(o[j] + o[j + 1], a[j] + a[j + 1])
                    for j in range(0, BLOCKS, 2)
                ]
                ordered = sorted(paired)
                med = statistics.median(ordered)
                gates[label, key] = med < Fraction(19, 20) and ordered[-2] < Fraction(
                    19, 20
                )
                line(
                    key + " Order/Mean",
                    median=med,
                    second_largest=ordered[-2],
                    maximum=ordered[-1],
                    aggregate=sum(o) / sum(a),
                    extra_ns=(sum(o) - sum(a)) / count,
                    slower_pairs=sum(v > 1 for v in ordered),
                )
                print("paired ratios", *(text(r) for r in paired))
        return gates


def paired_clocks(root, tables):
    machines = [Clocks("x86"), Clocks("arm")]
    staged = []
    count = 0
    with (
        (root / "clock/jobs").open("rb") as jobs,
        (root / "clock/records").open("rb") as x86,
        (root / "clock-arm/records/data").open("rb") as arm,
    ):
        for j in range(2 + BLOCKS * POSITIONS * 2):
            words = list(map(int, jobs.readline().split()))
            block, at = divmod(j - 2, POSITIONS * 2)
            if block < 0:
                index, beta = 0, j + 1
            else:
                k = at if block % 2 == 0 else 2 * POSITIONS - 1 - at
                index, b = divmod(k, 2)
                beta = b + 1
                if at == 0:
                    layout = words[6:]
                require(words[6:] == layout, "method order changed within block")
            a = read_job(words, j, index, beta, tables[index], x86)
            b = read_job(words, j, index, beta, tables[index], arm)
            require(
                a.slots == b.slots and a.vectors == b.vectors,
                "host deterministic mismatch",
            )
            if block < 0 or block % 2 == 0:
                for data in a.vectors:
                    compression(*unpack(len(a.slots), data))
            if block >= 0:
                payload = (words[1:6], a.slots, a.vectors)
                if block % 2 == 0:
                    staged.append((payload, words[6:]))
                else:
                    old, forward = staged.pop()
                    require(
                        old == payload and words[6:] == forward[::-1],
                        "reverse block mismatch",
                    )
                    count += 1
            machines[0].add(a, block)
            machines[1].add(b, block)
        require(
            not staged and not jobs.read(1) and not x86.read(1) and not arm.read(1),
            "trailing clocks",
        )
    print("Paired jobs excluding warm", count)
    results = [m.summarize() for m in machines]
    both = [k for k in results[0] if all(result[k] for result in results)]
    print("Clock thresholds satisfied on both CPUs", both)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, metavar="DIRECTORY")
    root = parser.parse_args().directory
    tables = menus(root)
    paired_clocks(root, tables)
    summarize_errors(tables, estimates(root, tables))


if __name__ == "__main__":
    main()
