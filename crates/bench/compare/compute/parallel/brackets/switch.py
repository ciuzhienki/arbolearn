"""Independently enclose the Switch comparison at penalty 1/4 with integers."""

from math import isqrt

# A pair (x, r) encloses [(x-r)/S, (x+r)/S]. One grid unit is 1/S.
S = 1 << 192
HALF = S // 2
PENALTY = S // 4
TERMINAL = (S, 0)
METRICS = (
    "value_bound",
    "probability_bound",
    "original_value",
    "original_probability",
    "gain",
    "loss",
    "value_error",
    "probability_error",
    "gap_error",
    "root_error",
)


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def ceil_product(x, y):
    return (x * y + S - 1) // S


def bonus(t):
    return (16 * (-1 if t // 17 % 2 else 1) + 13 * t % 11 - 5) * (S // 256)


def roots(x):
    return isqrt((x - HALF) ** 2 + PENALTY**2), isqrt((x + HALF) ** 2 + PENALTY**2)


def probabilities(x, u, v):
    # Errors in the roots contribute at most two units before integer division.
    return HALF + (x - HALF) * S // (2 * (PENALTY + u)), HALF - (x + HALF) * S // (
        2 * (PENALTY + v)
    )


def difference(t, x, r):
    # The derivative of the difference is in [0,1].
    u, v = roots(x)
    return bonus(t) + (v - u) // 2, r + 2, u, v


def reference(h):
    result = [TERMINAL] * (h + 1)
    for t in reversed(range(h)):
        result[t] = difference(t, *result[t + 1])[:2]
    return result


def advance(method, old):
    """Solve each affine recurrence in time order and total the old residuals."""
    h = len(old) - 1
    new = [TERMINAL] * (h + 1)
    width = radius = original = original_radius = 0
    for t in range(h - 1, 0, -1):
        x, r = old[t + 1]
        d, err, u, v = difference(t, x, r)
        residual = abs(old[t][0] - d)
        uncertainty = old[t][1] + err
        width += residual
        radius += uncertainty
        original += t * residual
        original_radius += t * uncertainty

        if method in ("Jacobi", "Midpoint"):
            new[t] = d, err
            continue
        if method == "Newton":
            # Each quotient loses up to five units. The slope varies by at most 2r.
            gradient = (((x + HALF) * S) // v - ((x - HALF) * S) // u) // 2
            spread = 8 + 2 * r
        elif method == "Posterior":
            gradient = S - sum(probabilities(x, u, v))
            spread = 6 + 2 * r
        else:
            raise ValueError(method)
        y, a = new[t + 1]
        # Split the product around y-x using the true slope bound of one.
        new[t] = (
            d + gradient * (y - x) // S,
            err + a + r + ceil_product(abs(y - x), spread) + 1,
        )

    return new, (width, radius), (original, original_radius)


def local(t, x, r):
    u, v = roots(x)
    raw = ((x - HALF - PENALTY + u) // 2, bonus(t) + (x - HALF - PENALTY + v) // 2)
    return raw, r + 2, probabilities(x, u, v), r + 3, (x - HALF, -x - HALF), r


def execute(t, probabilities, radius, values, error):
    """Evaluate the actual randomized actions against the two true successors."""
    result = []
    width = 0
    for s in (0, 1):
        delta = values[1 - s] - HALF - values[s]
        result.append(values[s] + s * bonus(t) + probabilities[s] * delta // S)
        width = max(width, error + ceil_product(radius, abs(delta)) + 1)
    return result, width


def evaluate(guess, truth):
    """Check every conditional choice and distinguish readout from execution."""
    totals = {}
    offset = target = offset_error = target_error = 0
    paid, payment_error = (0, S), 0
    wrong = uncertain = 0
    width = radius = 0

    def record(name, center, error):
        x, r = totals.get(name, (0, 0))
        totals[name] = max(x, center), max(r, error)

    for t in range(len(guess) - 2, -1, -1):
        f, a, p, q, gaps, r = local(t, *guess[t + 1])
        g, b, exact, e, reference_gaps, c = local(t, *truth[t + 1])
        paid, payment_error = execute(t, p, q, paid, payment_error)
        for s in (0, 1):
            delta = paid[s] - target - g[s]
            error = payment_error + target_error + b
            record("gain", delta, error)
            record("loss", -delta, error)
            if t == 0:
                record("root_error", abs(delta), error)
            record(
                "value_error",
                abs(offset + f[s] - target - g[s]),
                offset_error + a + target_error + b,
            )
            record("probability_error", abs(p[s] - exact[s]), q + e)
            record("gap_error", abs(gaps[s] - reference_gaps[s]), r + c)
            check(abs(gaps[s]) > r and abs(reference_gaps[s]) > c, "unresolved sign")
            check(abs(abs(gaps[s]) - width) > r + radius, "unresolved choice test")
            wrong += (gaps[s] > 0) != (reference_gaps[s] > 0)
            uncertain += abs(gaps[s]) < width

        offset += f[0]
        offset_error += a
        target += g[0]
        target_error += b
        d, err, _, _ = difference(t, *guess[t + 1])
        width += abs(d - guess[t][0])
        radius += err + guess[t][1]
    return totals, wrong, uncertain


def capped(x, r):
    return (S, 0) if x - r >= S else (min(S, x), r)


def fits(pair, inverse):
    x, r = pair
    check((x + r) * inverse <= S or (x - r) * inverse > S, "unresolved threshold")
    return (x + r) * inverse <= S


def interval(pair):
    """Print nonnegative intervals with outward rounding to 18 decimal places."""
    x, r = pair
    scale = 10**18

    def show(i):
        return f"{i // scale}.{i % scale:018d}"

    lo = max(0, x - r) * scale // S
    hi = ((x + r) * scale + S - 1) // S
    return f"[{show(lo)},{show(hi)}]"


def audit(h, expected_first):
    truth = reference(h)
    depth = h.bit_length() - 1
    by_work = 4 * (3 * h - 3) // h
    by_stage = 8 * depth
    for method in ("Jacobi", "Newton", "Midpoint", "Posterior"):
        guess = [(0, 0)] * h + [TERMINAL]
        jacobi = method == "Jacobi"
        limit = by_stage if jacobi else 4
        first = None
        show = (
            {expected_first - 1, expected_first, by_stage, by_work} if jacobi else {4}
        )
        for k in range(limit + 1):
            new, width, original = advance(method, guess)
            # Both widths coincide below one. The probability test is tighter.
            possible = fits(width, 100000)
            if possible or k in show or k == 0:
                totals, wrong, uncertain = evaluate(guess, truth)
                if k == 0:
                    check(wrong == 1, "unexpected initial choices")
                if possible:
                    check(wrong == uncertain == 0, "unexpected choice at qualification")
                    if first is None:
                        first = k
                if k in show:
                    x, r = width
                    old_prob = capped(4 * x, 4 * r)
                    old_value_pass = fits(original, 10000)
                    old_prob_pass = fits(old_prob, 100000)
                    if method == "Newton":
                        check(
                            old_value_pass == old_prob_pass == (h == 512), "old bounds"
                        )
                    result = {
                        "value_bound": width,
                        "probability_bound": capped(x, r),
                        "original_value": original,
                        "original_probability": old_prob,
                        **totals,
                    }
                    print(
                        h,
                        method,
                        k,
                        int(possible and not wrong),
                        wrong,
                        uncertain,
                        *(interval(result[name]) for name in METRICS),
                        sep="\t",
                    )
            guess = new
        expected = {"Newton": 4, "Jacobi": expected_first}.get(method)
        check(first == expected, f"unexpected first passing count for {method}")
    check(by_work < expected_first <= by_stage, "unexpected budget comparison")


if __name__ == "__main__":
    print(
        "horizon",
        "method",
        "k",
        "pass",
        "wrong",
        "uncertain",
        *METRICS,
        sep="\t",
    )
    audit(512, 72)
    audit(2048, 78)
