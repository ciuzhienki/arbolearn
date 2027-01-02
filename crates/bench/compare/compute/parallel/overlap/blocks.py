"""Paired outcomes, exact sufficient statistics, and conservative intervals."""

from bisect import bisect_left
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations
from time import perf_counter_ns

from catalog import CHOICES, CODES, COMPARISONS, NAMES, PACKET, RECORD
from geometry import COSTS, DEN, SETTINGS, TICKS, VARIANTS, limits, sqrt_up, truth
from oracle import oracle

CUTS = tuple(c * TICKS // 8 for c in COSTS)
CELLS = len(SETTINGS) * len(VARIANTS) * len(COSTS)
DIMS = len(NAMES)
SIGN_CHECKS = tuple(
    tuple(CODES.index(f"{design}.{method}") for method in ("T", "U", "Row"))
    for design in ("I", "G")
)


def scales(scene):
    t = truth(*scene)
    rows = [(0, 0, 0)]
    for c in COSTS:
        net, severe, gate = rows[-1]
        g = t.margin(c)
        rows.append(
            (
                net + g,
                severe + (g <= -DEN // 8) - (g >= DEN // 8),
                gate + t.avoidable(c),
            )
        )
    return rows


def log_lower(ratio):
    # Positive rational, at most 100 decimal digits in each integer.
    if not 0 < ratio or max(ratio.numerator, ratio.denominator) >= 10**100:
        raise ArithmeticError("outside the certified log domain")
    with localcontext() as ctx:
        ctx.prec = 72
        return F((Decimal(ratio.numerator) / ratio.denominator).ln()) - F(1, 10**60)


def disagreement_upper(value, bound, n):
    """Upper confidence limit from one-sided KL for independent bounded packets."""
    if n < 1 or not 0 <= value <= bound:
        raise ValueError("invalid sample support")
    if value == bound:
        return bound
    p = F(value, bound)
    left, right = 0, 1 << 45
    while right - left > 1:
        mid = (left + right) // 2
        q = F(mid, 1 << 45)
        if q <= p:
            left = mid
            continue
        kl = (1 - p) * log_lower((1 - p) / (1 - q))
        if p:
            kl += p * log_lower(p / q)
        if n * kl >= 9:
            right = mid
        else:
            left = mid
    return bound * right / (1 << 45)


def interval(values, unit, bound):
    n = len(values)
    if n <= 1 or any(abs(x) > unit * bound for x in values):
        raise ArithmeticError("invalid block data")
    total = sum(values)
    var = F(n * sum(v * v for v in values) - total * total, n * (n - 1) * unit * unit)
    radius = sqrt_up(22 * var / n) + 154 * bound / (3 * (n - 1))
    mean = F(total, n * unit)
    return mean - radius, mean + radius


def lower(x):
    return (x * 10**12 // 1) / 10**12


def upper(x):
    return -lower(-x)


class Packet:
    """Accumulate one public configuration across blocks before charging costs."""

    def __init__(self, scene, variant):
        self.scene = scene
        self.variant = variant
        self.prefix = scales(scene)
        self.hist = [[0] * 6 for _ in NAMES]
        self.sums = [0] * DIMS
        self.squares = [0] * DIMS
        self.bits = []

    def add(self, block, ticks, totals):
        bit = 1 << block
        # Cheap always reports a gross tie for its choice. No value is scored.
        for i, k in enumerate((*ticks, 0)):
            bucket = bisect_left(CUTS, k)
            self.hist[i][bucket] |= bit
            self.sums[i] += k
            self.squares[i] += k * k
            x, y, z = self.prefix[bucket]
            totals[i][0] += x
            totals[i][1] += y
            totals[i][2] += z

    def finish(self, n):
        for row in self.hist:
            if sum(x.bit_count() for x in row) != n or sum(row) != (1 << n) - 1:
                raise ArithmeticError("decision mask failure")
        self.bits = [[sum(row[k + 1 :]) for row in self.hist] for k in range(5)]


class Blocks:
    def __init__(self):
        self.rows = [Packet(s, v) for s in SETTINGS for v in VARIANTS]
        self.bounds, self.dev_range = limits()
        self.block = []
        self.audit_ns = 0
        self.checked = 0

    def read(self, words, scores, audit=True):
        n = len(words) // (PACKET.size * len(SETTINGS))
        if not n or len(words) != n * len(SETTINGS) * PACKET.size:
            raise ValueError("wrong words length")
        for b in range(n):
            totals = [[0, 0, 0] for _ in NAMES]
            for j, scene in enumerate(SETTINGS):
                offset = (b * len(SETTINGS) + j) * PACKET.size
                if audit:
                    start = perf_counter_ns()
                    expected = list(oracle(scene, PACKET.unpack_from(words, offset)))
                    self.audit_ns += perf_counter_ns() - start
                for v in range(len(VARIANTS)):
                    data = scores.read(RECORD.size)
                    if len(data) != RECORD.size:
                        raise ValueError("incomplete score file")
                    ticks = RECORD.unpack(data)
                    if audit:
                        if expected[v] != ticks:
                            i = next(
                                i for i, a in enumerate(ticks) if expected[v][i] != a
                            )
                            raise ArithmeticError(
                                (
                                    "endpoint",
                                    b,
                                    j,
                                    v,
                                    CODES[i],
                                    expected[v][i],
                                    ticks[i],
                                )
                            )
                        self.checked += len(ticks)
                    for t_index, u_index, row_index in SIGN_CHECKS:
                        if (
                            not (ticks[t_index] > 0)
                            == (ticks[u_index] > 0)
                            == (ticks[row_index] > 0)
                        ):
                            raise ArithmeticError("zero-cost ordering")
                    if not scene[2] and (ticks[-1] > 0) != (scene[0] > 0):
                        raise ArithmeticError("mirror sign")
                    self.rows[j * len(VARIANTS) + v].add(b, ticks, totals)
            self.block.append(totals)
        if scores.read(1):
            raise ValueError("trailing scores")
        for row in self.rows:
            row.finish(n)
        return self

    def compare(self, i, j):
        n = len(self.block)
        nt = n * CELLS
        wins = losses = worst = weight = ties = net = severe = gate = raw = 0
        for row in self.rows:
            t = truth(*row.scene)
            for c, bits in zip(COSTS, row.bits, strict=True):
                x, y = bits[i], bits[j]
                more = (x & ~y).bit_count()
                fewer = (~x & y).bit_count()
                g = t.margin(c)
                plus, minus = (more, fewer) if g > 0 else (fewer, more)
                if g:
                    wins += plus
                    losses += minus
                    if minus:
                        worst = max(worst, abs(g))
                else:
                    ties += plus + minus
                weight += (more + fewer) * abs(g)
                net += (more - fewer) * g
                severe += (more - fewer) * ((g <= -DEN // 8) - (g >= DEN // 8))
                gate += (more - fewer) * t.avoidable(c)
                raw += (more - fewer) * (t.ga - t.gb)
        samples = tuple(tuple(b[i][k] - b[j][k] for b in self.block) for k in range(3))
        if tuple(map(sum, samples)) != (net, severe, gate):
            raise ArithmeticError("block and decision totals disagree")
        record = {
            "candidate": NAMES[i],
            "other": NAMES[j],
            "wins": wins,
            "losses": losses,
            "worst_regression": worst / DEN,
            "disagreement": (wins + losses + ties) / nt,
            "weighted_disagreement": weight / (DEN * nt),
            "net_gain": net / (DEN * nt),
            "excess_severe": severe / nt,
            "excess_avoidable": gate / (DEN * nt),
            "raw_gate_change": raw / (DEN * nt),
        }
        return record, samples, F(weight, DEN * nt)

    def report(self, phase):
        n = len(self.block)
        result = {}
        for access, i, j in COMPARISONS:
            row, samples, value = self.compare(i, j)
            if phase == "dev":
                ub = disagreement_upper(value, self.dev_range, n * len(SETTINGS))
                row["weighted_upper"] = upper(ub)
                row["ceiling_exact"] = str(ub)
                row["exclude_for_budget_ceiling"] = NAMES[j] != "Cheap" and ub < F(
                    1, 200
                )
            elif phase == "main":
                ci = [
                    interval(sample, unit, bound)
                    for sample, unit, bound in zip(
                        samples,
                        (DEN * CELLS, CELLS, DEN * CELLS),
                        self.bounds,
                        strict=True,
                    )
                ]
                row["intervals"] = {
                    k: [lower(a), upper(b)]
                    for (a, b), k in zip(
                        ci, ("net", "severe", "avoidable"), strict=True
                    )
                }
                row["intervals_exact"] = [[str(x), str(y)] for x, y in ci]
                row["pair_limits_met"] = (
                    ci[0][0] > F(1, 200)
                    and ci[1][1] <= F(1, 40)
                    and ci[2][1] <= F(1, 400)
                )
            else:
                raise ValueError("invalid phase")
            result.setdefault(access, []).append(row)
        result["candidate_pairs"] = [
            self.compare(i, j)[0] for i, j in combinations(CHOICES, 2)
        ]
        result["vs_direct"] = [self.compare(i, 0)[0] for i in range(1, DIMS)]
        return result
