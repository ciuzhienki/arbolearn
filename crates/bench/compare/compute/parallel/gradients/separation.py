"""Check the strict separation bounds using rational arithmetic, without records."""

import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# isort: split
from boards.oracle import SCALE, factor


def certificate():
    n, k = 256, 4
    low, high, a, b = (factor(q, 1) for q in (-SCALE, SCALE, -SCALE // 50, SCALE // 50))
    if not 0 < low < a < b < high:
        raise ArithmeticError("invalid interval")
    z = F(a, a + (n - 1) * b)
    t = F(b, b + (n - 1) * a)
    y = F(low, low + (n - 1) * a)
    rate = 1 - F((n - 1) * low, (n - 1) * low + high) ** k
    radius = F(b - a, high) * F(high - low, a - low)
    mse_up = (1 - 2 * z + t) * radius**2
    mse_down = n * max(F(0), (1 - rate) * z - y) ** 2 / (rate * (1 - rate))
    spread = t - z + radius * (1 + t - z)
    integrated = (1 + 2 * (t - z)) / 3
    if not 0 <= spread < 1 or not 0 < integrated < 1:
        raise ArithmeticError("exponential envelope")
    # For 0 <= x < 16, (1 - x/16)^16 <= exp(-x).
    eta = 2
    loss_up = mse_up / (2 * n * (1 - eta * spread / 16) ** 16)
    loss_down = mse_down * (1 - eta * integrated / 16) ** 16 / (2 * n)
    if not 0 < mse_up < mse_down or not 0 < loss_up < loss_down:
        raise ArithmeticError("inconclusive comparison")
    # Half of the hidden multipliers at each endpoint a,b. At any positive
    # step eta the deterministic first-order gain is eta * signal.
    signal = F(b - a, b + a) ** 2 / n
    step = F(1, 10)
    dense_penalty = step**2 * signal / (2 * n * (1 - step * (t - z) / 16) ** 16)
    progress = step * signal - dense_penalty - loss_up * step**2
    best_competitor = signal**2 / (4 * loss_down)
    if 2 * signal >= 4 * loss_down or not progress > best_competitor > 0:
        raise ArithmeticError("inconclusive step comparison")
    return {
        "budget": n * rate,
        "signed_risk_max": mse_up,
        "nonnegative_risk_min": mse_down,
        "signed_range_max": spread,
        "signed_excess_coefficient_max": loss_up,
        "simplex_excess_coefficient_min": loss_down,
        "balanced_signed_gain_min": progress,
        "balanced_simplex_gain_max": best_competitor,
    }


if __name__ == "__main__":
    for name, value in certificate().items():
        print(name, format(float(value), ".12g"))
