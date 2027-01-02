"""Independent traversal checks and conservative time matching for each measured instance."""

from fractions import Fraction
from hashlib import sha256
from random import Random
from statistics import median

from start import (
    RULES,
    UNIT,
    Witness,
    exact,
    fill,
    offers,
    ordering,
    quote,
    replay,
    take,
)

LIMITS = (0, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, -1)
SLOTS = (0, 1, 7, 11)
AXIS, WARM, PASS, DENSITY, JOINT, DIRECT, FLOOR, EXACT = range(0, 128, 16)
CALIBRATE = [*range(len(LIMITS)), WARM, WARM + 1]
MEASURE = [
    *range(len(LIMITS)),
    *(m + i for m in (WARM, PASS, DENSITY, JOINT) for i in SLOTS),
    DIRECT,
]
TRAIL = [EXACT, FLOOR + 11]
BLOCK = 8
TRIALS = 3
REPEATS = 5


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def commands(key, index):
    seed = sha256(key + bytes([index]) + b"order").digest()
    rng = Random(int.from_bytes(seed, "big"))
    out = []
    for series, rounds in ((CALIBRATE, TRIALS), (MEASURE, REPEATS)):
        for _ in range(rounds):
            order = series.copy()
            rng.shuffle(order)
            out.extend(order)
    return out


def request(plans, key):
    text = []
    for i, p in enumerate(plans):
        width = len(p.stages[0]) - 1
        require(all(len(row) == width + 1 for row in p.stages), "fixed menu size")
        row = [i, len(p.stages), width, *p.capacity]
        for stage in p.stages:
            for r, c in stage[1:]:
                row.extend((r, *c))
        row.extend(commands(key, i))
        text.append(" ".join(map(str, row)) + "\n")
    return "".join(text).encode()


def encode(w):
    return w.gain, sum(a * 3**i for i, a in enumerate(reversed(w.path)))


def proposal(plan, method, prices, order):
    """Infer operation counts separately from the choice of the best feasible witness."""
    best = fill(plan, order, ())[0]
    stats = [0] * 6
    if method not in (WARM, PASS, DENSITY, DIRECT):
        return best, stats
    rules = ("Pass", "Density") if method == DIRECT else (RULES[method // 16],)
    for rule in rules:
        if rule not in ("Pass", "Density", "Warm"):
            continue
        for j in range(2):
            jobs = offers(plan, rule, prices, j)
            trial, calls = fill(plan, order, jobs)
            best = min(best, trial, key=Witness.rank)
            stats[5] += 1
            requested = sum(a != 0 for _, a in jobs)
            accepted = 0
            left = plan.capacity
            for t, a in jobs:
                if a:
                    after = take(left, plan.stages[t][a][1])
                    if min(after) >= 0:
                        left = after
                        accepted += 1
            stats[0] += requested
            stats[1] += requested - accepted
            stats[2] += calls - requested
            stats[3] += calls - requested - sum(a != 0 for a in trial.path) + accepted
            if rule == "Density":
                ranks = [
                    Fraction(plan.stages[t][a][0], plan.stages[t][a][1][j])
                    for t, a in sorted(jobs)
                ]
                stats[4] += sum(
                    min(t, 1 + sum(x < r for x in ranks[:t]))
                    for t, r in enumerate(ranks)
                )
    return best, stats


def expected(plan):
    """Recompute all endpoints, starting solutions, and critical operation counts."""
    axis, scans = quote(plan, "Axis", 0)
    order, _, greedy, compares = ordering(plan)
    free = UNIT * sum(max(r for r, _ in stage) for stage in plan.stages)
    optimum = exact(plan)
    result = {EXACT: tuple(optimum)}
    for m in (AXIS, WARM, PASS, DENSITY, JOINT, DIRECT, FLOOR):
        best, stats = proposal(plan, m, axis, order)
        if m == DIRECT:
            result[m] = (
                0,
                0,
                0,
                free,
                *encode(best),
                free // UNIT,
                0,
                0,
                0,
                1,
                1,
                0,
                0,
                greedy,
                compares,
                0,
                *encode(best),
                *stats,
                0,
                0,
            )
            continue
        rule = "Floor" if m == FLOOR else RULES[m // 16]
        slots = range(len(LIMITS)) if m == AXIS else (11,) if m == FLOOR else SLOTS
        _, frames = replay(plan, rule, {LIMITS[i] for i in slots} | {0})
        by_step = {r.counts[0]: r for r in frames}
        if m != FLOOR:
            require(best == frames[0].best, "starting solution")
        start = encode(frames[0].best)
        vectors = [(axis[0], 0), (0, axis[1])]
        joint = (0, 0)
        if m == JOINT:
            joint = quote(plan, "Iterate", 0)[0]
            vectors.append(joint)
        raw = min(
            p * plan.capacity[0]
            + q * plan.capacity[1]
            + sum(
                max(r * UNIT - p * c[0] - q * c[1] for r, c in row)
                for row in plan.stages
            )
            for p, q in vectors
        )
        for i in slots:
            snap = by_step.get(LIMITS[i], frames[-1])
            n, cuts, leaves, peak, checks, failed = snap.counts
            result[m + i] = (
                *axis,
                scans + 9 * (m == JOINT),
                raw,
                *encode(snap.best),
                snap.upper,
                n,
                cuts,
                leaves,
                snap.pending,
                peak,
                checks,
                failed,
                greedy,
                compares,
                0,
                *start,
                *stats,
                *joint,
            )
            base = result[i]
            require(
                n <= base[7]
                and (i != 11 or peak <= base[11])
                and base[4] <= snap.best.gain <= optimum.gain <= snap.upper <= base[6],
                "dominance",
            )
            if snap.best.gain == base[4]:
                require(result[m + i][5] <= base[5], "prefix ties")
            if i == 11:
                require(
                    result[m + i][4:6] == (optimum.gain, optimum.path),
                    "canonical solution",
                )
    for m in (AXIS, WARM, PASS, DENSITY):
        require(result[FLOOR + 11][7] <= result[m + 11][7], "incumbent floor")
    return result


def match(ns):
    """Use the next higher rung than any affordable Axis budget, with a minimum of 32."""
    allowance = max(ns[WARM + 1], ns[1] + max(0, ns[WARM] - ns[0]))
    last = len(LIMITS) - 1
    affordable = max(i for i in range(1, last + 1) if ns[i] <= allowance)
    return min(last, affordable + 1), allowance


def verify(payload, plans, key):
    lines = iter(payload.splitlines())
    jobs = []
    for i, plan in enumerate(plans):
        rows = expected(plan)
        clocks = (
            {code: [] for code in CALIBRATE},
            {code: [] for code in MEASURE + TRAIL},
        )
        for k, code in enumerate(commands(key, i) + TRAIL):
            fields = list(map(int, next(lines, b"").split()))
            require(
                len(fields) > 3 and fields[:2] == [i, code] and fields[2] > 0,
                "clock or order",
            )
            require(tuple(fields[3:]) == rows[code], f"plan {i}, command {code}")
            clocks[int(k >= len(CALIBRATE) * TRIALS)][code].append(fields[2])
        calibration, measured = ({k: median(v) for k, v in d.items()} for d in clocks)
        chosen, target = match(calibration)
        jobs.append((rows, calibration, measured, chosen, target))
    require(next(lines, None) is None, "unexpected data")
    return jobs
