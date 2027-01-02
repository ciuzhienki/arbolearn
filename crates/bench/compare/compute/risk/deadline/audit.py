"""Independently reconstruct calibration, allocation, and individual trajectory probabilities."""

import math
from collections import defaultdict
from struct import Struct, unpack
from typing import NamedTuple

from build import WIDTH, H, require

D = (6, 2, 8, 4, 8, 2, 6, 4, 8, 2)
BANK = Struct("<20d10B255s")
MASK = int.from_bytes(b"U" * 255, "little")


class Tape(NamedTuple):
    p: tuple
    q: tuple
    order: tuple
    events: int

    def cell(self, j, n):
        require(n < 102, "draw overflow")
        code = self.events >> (2 * (102 * j + n))
        return D[j] + 4 * (code & 1), code >> 1 & 1

    @property
    def ticks(self):
        return 102 * sum(D) + 4 * (self.events & MASK).bit_count()


def tapes(raw, width, count):
    require(len(raw) == count * WIDTH, "bank size")
    for i, row in enumerate(BANK.iter_unpack(raw)):
        p, q, order = row[:10], row[10:20], row[20:30]
        require(sorted(order) == list(range(10)), "tie order")
        b = i % width
        for j, rate in enumerate(p):
            low, high = (0.002, 0.04)
            if not j % 2:
                low, high = 0, 0.005
            elif b == 1:
                high = 0.12
            elif b == 2 and j in (5, 9) or b == 3 and j in (1, 7):
                low, high = 0.08, 0.30
            require(low <= rate <= high, "fall law")
            require(
                0.55 <= q[j] <= 0.85 if b == 3 else 0.15 <= q[j] <= 0.55, "delay law"
            )
        yield Tape(p, q, order, int.from_bytes(row[30], "little"))


def history(tape):
    n = len(tape)
    costs = 0
    priors = []
    rows = [
        ["event", "row", "pairs", "events", "doubles", "mean", "single_row_k", "slot_k"]
    ]
    for event in ("fall", "delay"):
        for j in range(10):
            count = both = 0
            for bank in tape:
                pair = [bank.cell(j, i) for i in (0, 1)]
                if event == "fall":
                    costs += sum(x for x, _ in pair)
                    total = sum(a for _, a in pair)
                else:
                    total = sum(x > D[j] for x, _ in pair)
                count += total
                both += total == 2
            p = (count + 0.5) / (2 * n + 1)
            var = both / n - p * p
            k = math.inf if var <= 0 else max(0, p * (1 - p) / var - 1)
            rows.append(
                [event, j, n, count, both, p, k if math.isfinite(k) else "pooled"]
            )
        for j in range(10):
            group = rows[-10 + j % 2 :: 2]
            cov = sum(r[4] / n - r[5] ** 2 for r in group)
            den = sum(r[5] * (1 - r[5]) for r in group)
            k = math.inf if cov <= 0 else max(0, den / cov - 1)
            rows[-10 + j].append(k if math.isfinite(k) else "pooled")
            priors.append((rows[-10 + j][5], k))
    return costs, priors, rows


def allocation(bank, prior, line):
    cap, scheme, cal, express, tail, censored, dropped = map(int, line[1:8])
    require(line[8].startswith(b"."), "missing trace prefix")
    trace = [i - 97 for i in line[8][1:]]
    require(all(0 <= j < 10 for j in trace), "row label")
    ticks, n, hits, late, draws = ([0] * 10 for _ in range(5))
    used = fast = discard = partial = lost = base = 0
    for step, j in enumerate(trace):
        left = cap - used
        require(left > 0, "extra draw")
        eligible = [r for r in bank.order if D[r] + 4 <= left]
        if step < 20:
            require(j == step // 2 and j in eligible, "local calibration")
        elif eligible:
            if scheme < 5:
                target = bool(
                    scheme > 0 and (scheme == 4 or fast * 4 <= (used - base) * scheme)
                )
                eligible = [r for r in eligible if r % 2 == target] or eligible
            key = ticks if scheme == 6 else n
            require(min(eligible, key=key.__getitem__) == j, "probe allocation")
        else:
            require(j == min(bank.order, key=D.__getitem__), "tail choice")
        duration, fall = bank.cell(j, draws[j])
        draws[j] += 1
        amount = min(duration, left)
        if eligible:
            require(amount == duration, "incomplete release")
            ticks[j] += amount
            n[j] += 1
            hits[j] += fall
            late[j] += amount > D[j]
        else:
            discard += amount
            partial += duration > left
            lost += duration <= left
        used += amount
        if step < 20:
            base = used
        else:
            fast += amount * (j % 2)
    require(
        (used, base, fast, discard, partial, lost)
        == (cap, cal, express, tail, censored, dropped),
        "tick ledger",
    )
    require((not cap and not trace) or 100 <= cal <= 180, "local cost")
    fitted = unpack(">20d", bytes.fromhex(line[9].decode()))
    for pos, ((p, k), rate) in enumerate(zip(prior, fitted, strict=True)):
        j = pos % 10
        x = (hits if pos < 10 else late)[j]
        want = p if n[j] == 0 or math.isinf(k) else (x + k * p) / (n[j] + k)
        require(abs(rate - want) < 1e-12, "posterior")
    bill = (1, cap, cal, express, len(trace), tail, censored, dropped, *n)
    return bill, fitted


def independent(model, checkpoint, h, menu):
    """Propagate exact fall counts using sparse paths indexed by elapsed time."""
    p, q = model[:10], model[10:]
    ticks = any_fall = repeat = two = excess = goal = partial = cut = idle = at_root = (
        issues
    ) = 0.0
    stages = [defaultdict(float) for _ in range(h + 1)]
    stages[0][0, 0] = 1.0
    for elapsed, row in enumerate(stages):
        for (s, k), weight in row.items():
            if not weight:
                continue
            left = h - elapsed
            if s == 5 or left < sum(D[2 * s + 1 :: 2]):
                goal += weight * (s == 5)
                delay = 0 if s == 5 else left
                ticks += weight * delay
                idle += weight * delay
                at_root += weight * delay * (s == 0)
                any_fall += weight * (k > 0)
                repeat += weight * max(0, k - 1)
                two += weight * (k >= 2)
                excess += weight * max(0, elapsed + delay + 99 * k - 200)
                continue
            choice = (
                (menu >> s) & 1 if isinstance(menu, int) else menu[s] >> (left // 2) & 1
            )
            if D[s * 2] + sum(D[2 * s + 3 :: 2]) > left:
                choice = 1
            j = s * 2 + choice
            issues += weight
            for duration, prob in ((D[j], 1 - q[j]), (D[j] + 4, q[j])):
                w = weight * prob
                t = min(duration, left)
                ticks += t * w
                at_root += t * w * (s == 0)
                if duration > left:
                    partial += t * w
                    cut += w
                    stages[h][s, k] += w
                else:
                    stages[elapsed + t][s + 1, k] += w * (1 - p[j])
                    dest = max(0, s - 1) if checkpoint else 0
                    stages[elapsed + t][dest, k + 1] += w * p[j]
    return (
        -(ticks + 99 * (any_fall + repeat)),
        goal,
        any_fall,
        repeat,
        two,
        excess,
        ticks,
        partial,
        cut,
        idle,
        at_root,
        issues,
    )


class Decision(NamedTuple):
    mask: int
    solves: int
    failed: int
    weight: float
    targets: tuple
    ends: tuple
    scores: tuple


def check_score(x, h):
    require(len(x) == 12 and abs(x[0] + x[6] + 99 * (x[2] + x[3])) < 1e-8, "return")
    require(all(0 <= a <= 1 + 1e-8 for a in (x[1], x[2], x[4], x[8])), "event")
    require(
        x[1] + x[8] <= 1 + 1e-8 and x[4] <= min(x[2], x[3]) + 1e-8,
        "completion or repeat",
    )
    require(
        x[6] <= h + 1e-8 and x[7] + x[9] <= x[6] + 1e-8 and x[10] <= x[6] + 1e-8, "time"
    )
    require(x[5] >= -1e-8 and x[5] <= max(0, -x[0]) + 1e-8, "shortfall")


def enumerate_menus(model, checkpoint, h):
    """Enumerate all fixed continuations and take cell minima in mask order."""
    p, q = model[:10], model[10:]
    top = {}
    for code in range(32):
        cost = {}
        for left in range(0, h + 1, 2):
            cost[left, 5] = 0.0
            for s in range(5):
                later = sum(D[2 * s + 3 :: 2])
                if left < D[2 * s + 1] + later:
                    cost[left, s] = float(left)
                    continue
                fast = ((code >> s) & 1) or left < D[2 * s] + later
                j = 2 * s + int(fast)
                landing = max(0, s - 1) if checkpoint else 0
                terms = []
                for ticks in (D[j], D[j] + 4):
                    t = left - ticks
                    if t < 0:
                        terms.append(float(left))
                    else:
                        future = (1 - p[j]) * cost[t, s + 1] + p[j] * cost[t, landing]
                        terms.append(future + (ticks + 99 * p[j]))
                price = (1 - q[j]) * terms[0] + q[j] * terms[1]
                cost[left, s] = price
                if (left, s) not in top or price < top[left, s][0]:
                    top[left, s] = (price, code, int(fast))
    refreshed = [0] * 5
    for (left, s), (_, _, fast) in top.items():
        refreshed[s] |= fast << (left // 2)
    return top[h, 0][1], tuple(refreshed)


def decision(line, bank, checkpoint, fitted, spot):
    require(len(line) == 78 and line[0] == b"R", "decision fields")
    h, mask, solves, failed = map(int, line[1:5])
    require(
        h in H and 0 <= mask < 32 and failed in (0, 1) and 0 <= solves <= 64,
        "plan",
    )
    w, *g = map(float, line[5:9])
    require(0 <= w <= 1 and g[2] + 1e-8 >= g[0], "fitted completion")
    ends = tuple(map(float, line[14:18]))
    rows = tuple(tuple(map(float, line[i : i + 12])) for i in range(18, 78, 12))
    for z in rows:
        check_score(z, h)
    for i in range(2):
        require(
            abs(rows[2][i] - (1 - w) * ends[2 * i] - w * ends[2 * i + 1]) < 1e-8,
            "weighted endpoint",
        )
    if spot:
        menus = [mask]
        for raw in line[9:14]:
            require(len(raw) == 30, "policy size")
            menus.append(tuple(int(raw[j : j + 6], 16) for j in range(0, 30, 6)))

        require(
            (mask, menus[4]) == enumerate_menus(fitted, checkpoint, h),
            "route or refresh mismatch",
        )

        def score(law):
            a, b, x, y, c, d = [independent(law, checkpoint, h, m) for m in menus]
            z = [(1 - w) * l + w * r for l, r in zip(x, y, strict=True)]
            return a, b, z, c, d

        truth = score(bank.p + bank.q)
        for one, two in zip(rows, truth, strict=True):
            require(
                max(abs(a - b) for a, b in zip(one, two, strict=True)) < 1e-8,
                "independent counts",
            )
        plan = score(fitted)
        require(
            all(abs(t - u[1]) < 1e-8 for t, u in zip(g, plan[:3], strict=True)),
            "fitted goals",
        )
        require(
            plan[1][0] >= max(a[0] for a in plan) - 1e-8
            and plan[4][1] >= max(a[1] for a in plan) - 1e-8,
            "free or finish",
        )
        require(plan[2][0] >= plan[0][0] - 1e-8, "predicted loss")
    return Decision(mask, solves, failed, w, tuple(g), ends, rows)
