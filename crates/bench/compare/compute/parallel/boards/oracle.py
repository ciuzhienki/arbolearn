"""Independent single-menu audit with integer exponential enclosures. Python 3.11+."""

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction as F

UNIT = 1 << 24
SCALE = 10**9


def _nearest(num, den):
    q, r = divmod(num, den)
    return q + int(2 * r > den or (2 * r == den and q % 2))


def factor(q, beta):
    """Return round-even(2^24 exp(beta*q/10^9)), with no libm or decimal exp."""
    if (
        type(q) is not int
        or abs(q) > SCALE
        or type(beta) is not int
        or beta not in (1, 4)
    ):
        raise ValueError("expected signed integer score and beta in {1,4}")
    if q == 0:
        return UNIT
    x = beta * abs(q)
    power = numerator = denominator = 1
    degree = 0
    while True:
        for _ in range(8):
            degree += 1
            z = degree * SCALE
            power *= x
            numerator = numerator * z + power
            denominator *= z
        # Next term times a geometric tail, with ratio at most x/((degree+2)*SCALE).
        c = (degree + 1) * ((degree + 2) * SCALE - x)
        lo = numerator * c
        hi = lo + power * x * (degree + 2)
        d = denominator * c
        if q < 0:
            a, b = _nearest(UNIT * d, hi), _nearest(UNIT * d, lo)
        else:
            a, b = _nearest(UNIT * lo, d), _nearest(UNIT * hi, d)
        if a == b:
            return a


def _total(values):
    """Balanced rational addition, grouping terms with identical denominators."""
    groups = {}
    for x in values:
        groups[x.denominator] = groups.get(x.denominator, 0) + x.numerator
    v = [F(y, z) for z, y in groups.items()]
    while len(v) > 1:
        v = [sum(v[i : i + 2], F()) for i in range(0, len(v), 2)]
    return v[0] if v else F()


def _floor(w, budget):
    # Locate the dual breakpoint of sum_i min(1, w_i / t) = budget.
    bins = sorted(w, reverse=True)
    tail = [0] * (len(w) + 1)
    for j in reversed(range(len(w))):
        tail[j] = tail[j + 1] + bins[j]
    left, right = 0, len(w) - 1
    while left < right:
        j = (left + right) // 2
        if j + F(tail[j], bins[j]) >= budget:
            right = j
        else:
            left = j + 1
    threshold = tail[left] / (budget - left)
    square_sum = sum(x * x for x in bins[left:])
    return (threshold * tail[left] - square_sum) / tail[0] ** 2


def _quality(p, f, subset):
    # Jumps evaluated via positive terms z log(1+z) and z - log(1+z).
    if len(subset) < 2:
        return Decimal(0), Decimal(0)
    ph = sum(p[i] for i in subset)
    sh = sum(p[i] * f[i] for i in subset)
    with localcontext() as ctx:
        ctx.prec = 48
        ctx.rounding = ROUND_HALF_EVEN
        raw = regular = Decimal(0)
        for i in subset:
            excess = ph * f[i] - sh
            if excess == 0:
                continue
            z = Decimal(excess) / sh
            if abs(z) < Decimal("1e-6"):
                phi = sum((-z) ** j / j for j in range(2, 11))
                log_ratio = z - phi
            else:
                log_ratio = (1 + z).ln()
                phi = z - log_ratio
            raw += p[i] * z * log_ratio
            regular += p[i] * phi
        return raw / sum(p), regular / sum(p)


def _pair_error(p, factors, a, b, k):
    # Replay independent acceptance coins twice, sharing one precomputed list.
    # A disagreement can arise only after the first split in the two decisions.
    scores = [x * y for x, y in zip(p, factors, strict=True)]
    total = sum(scores)
    stop = sum(p) * b * (b - a) - sum(
        x * (b - y) ** 2 for x, y in zip(p, factors, strict=True)
    )
    separate = sum(
        2 * x * (y - a) * (b - y) * (total - w)
        for x, y, w in zip(p, factors, scores, strict=True)
    )
    diff = F(separate, total * stop)
    onehot = 1 - F(sum(w * w for w in scores), total**2)
    return (onehot - diff) / k, onehot / k


def _law(p, w, chosen):
    inside = set(chosen)
    ph = sum(p[i] for i in inside)
    sh = sum(w[i] for i in inside)
    total = sum(p)
    return tuple(
        F(ph * s, total * sh) if i in inside else F(x, total)
        for i, (x, s) in enumerate(zip(p, w, strict=True))
    )


def _distance(u, v):
    return sum(((x - y) ** 2 for x, y in zip(u, v, strict=True)), F())


def _qvalue(law, q):
    return sum(x * y for x, y in zip(law, q, strict=True)) / SCALE


def check(prior, q, beta, k):
    """Audit one fixed menu. Scores, costs, and discrete decisions use exact arithmetic."""
    p = tuple(prior)
    q = tuple(q)
    n = len(p)
    if not n or n != len(q) or any(type(x) is not int or x <= 0 for x in p):
        raise ValueError("expected nonempty aligned data and positive integer prior")
    if type(k) is not int or k not in (1, 4):
        raise ValueError("expected k in {1,4}")
    if any(type(x) is not int or abs(x) > SCALE for x in q):
        raise ValueError("score must be an integer in [-10^9,10^9]")
    a, b = factor(-SCALE, beta), factor(SCALE, beta)
    values = {x: factor(x, beta) for x in set(q)}
    f = tuple(values[x] for x in q)
    w = tuple(x * y for x, y in zip(p, f, strict=True))
    total = sum(p)
    st = sum(w)
    idx = sorted(range(n), key=lambda i: (-p[i], i))
    start = tuple(F(x, total) for x in p)
    target = tuple(F(x, st) for x in w)
    # Use the largest attainable mass of coordinate i.
    inclusion = tuple(1 - (1 - F(x * b, x * b + (total - x) * a)) ** k for x in p)
    budget = _total(inclusion)
    lower = _total(y * y * (1 - r) / r for y, r in zip(target, inclusion, strict=True))
    teacher, sample = _pair_error(p, f, a, b, k)
    support = _floor(w, budget)
    if not 1 <= budget <= n or not 0 <= support <= lower <= teacher <= sample:
        raise ArithmeticError("inconsistent lower or upper bound")
    # Max prefix subject to the probability of seeing each outside label.
    unseen = [(total - x) ** k for x in p]
    power = total**k
    h = n
    needed = n * power
    allowed = budget.numerator * power // budget.denominator
    while needed > allowed:
        h -= 1
        needed -= unseen[idx[h]]
    paid = F(needed, power)
    choose = idx[:h]
    head = _law(p, w, choose)
    prior_mse = _distance(start, target)
    head_mse = _distance(head, target)
    # An output with only label probabilities needs no scores for prior fallbacks.
    m = budget.numerator // budget.denominator
    cheap = _law(p, w, idx[:m])
    cheap_mse = _distance(cheap, target)
    next_mse = _distance(_law(p, w, idx[: m + 1]), target) if m < n else F()
    chance = budget - m
    interp = (1 - chance) * cheap_mse + chance * next_mse
    rate = budget / n
    skip = 1 - rate
    mixed = skip * prior_mse
    corrected = mixed / rate
    slack = F(min(f) * total, st) - skip
    certified = F(a * total, b * total - (b - a) * min(p)) - skip
    if slack < certified:
        raise ArithmeticError("invalid prequery positivity certificate")
    old, new, prefix = (_qvalue(y, q) for y in (start, target, head))
    h_lift, h_objective = _quality(p, f, choose)
    t_lift, t_objective = _quality(p, f, idx)
    result = {
        "tickets": F(k * b, a),
        "inclusion_floor": lower,
        "teacher_mse": teacher,
        "head_mass": sum(start[i] for i in choose),
        "target_mass": sum(target[i] for i in choose),
        "prior_mse": prior_mse,
        "sample_mse": sample,
        "support_floor": support,
        "dense_rate": rate,
        "mixed_mse": mixed,
        "corrected_mse": corrected,
        "simplex_slack": slack,
        "head_mse": head_mse,
        "head_lift": h_lift,
        "target_lift": t_lift,
        "head_objective": h_objective,
        "target_objective": t_objective,
        "certified_slack": certified,
        "skip_rate": skip,
        "head_budget_room": budget - paid,
        "label_head_mse": cheap_mse,
        "interpolated_head_mse": interp,
        "best_probability_mse": min(mixed, head_mse),
        "best_label_only_mse": min(mixed, head_mse, cheap_mse, interp),
        "prior_q": old,
        "target_q": new,
        "head_q": prefix,
        "greedy_prior_q": F(q[idx[0]], SCALE),
        "target_vs_prior_mode": new - F(q[idx[0]], SCALE),
        "head_vs_prior_mode": prefix - F(q[idx[0]], SCALE),
        "target_q_gain": new - old,
        "head_q_gain": prefix - old,
        "target_half_win_gain": (new - old) / 2,
        "head_half_win_gain": (prefix - old) / 2,
        "label_head_q_gain": _qvalue(cheap, q) - old,
        "quantized_gain_error": F(t_lift) / beta - (new - old),
    }
    return {
        **{key: float(x) for key, x in result.items()},
        "queries": budget,
        "head_cost": paid,
        "h": h,
        "label_h": m,
        "scores": w,
        "factors": f,
        "lo": a,
        "hi": b,
        "inclusion": tuple(map(float, inclusion)),
        "inclusion_exact": inclusion,
        "simplex_ok": slack >= 0,
        "simplex_certified": certified >= 0,
    }
