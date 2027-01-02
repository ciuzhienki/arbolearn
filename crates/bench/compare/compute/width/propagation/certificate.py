"""Post hoc proofs for the fixed thresholds. No access to deployment outcomes."""
# usage: python3 -BS certificate.py

from fractions import Fraction as F
from functools import cache


def choose(order, read, rows=4):
    """Test the greedy pair event. Independent need not agree away from four rows."""
    high = order == "Offer"
    for first in range(0, 2 * rows, 2):
        if read(first) == high and read(first + 1) == high:
            return high
    return not high


@cache
def minimum(fresh, pending):
    """Exact decision with fair independent bits. Each test costs one."""
    costs = []
    if pending:
        costs.append(1 + minimum(fresh, pending - 1) / 2)
    if fresh:
        costs.append(
            1 + (minimum(fresh - 1, pending) + minimum(fresh - 1, pending + 1)) / 2
        )
    return min(costs, default=F(0))


def joint(signal, overlap):
    """Four equally likely outcome masks with the specified forecast margins."""
    worlds = []
    for u in range(4):
        y = 0
        for i in range(8):
            limit = 3 if signal & (1 << i) else 1
            if overlap:
                point = (u - i // 2) % 4
            else:
                point = u if i % 2 == 0 else 3 - u
            if point < limit:
                y |= 1 << i
        worlds.append(y)
    return worlds


def certificate_range(rows, cols, low, high):
    no_witness = 1 - (1 - low * high ** (cols - 1)) ** rows
    witness = 1 - (1 - high**cols) * (1 - low**cols) ** (rows - 1)
    return no_witness, witness


def interval(order, rows):
    """Thresholds permitting both decisions. Include the lower end. Return None for an empty range."""
    if rows < 1 or order not in ("Offer", "Demand"):
        raise ValueError("invalid contract")
    low, high = F(1, 4), F(3, 4)
    left, right = certificate_range(rows, 2, low, high)
    if order == "Demand":
        left, right = 1 - right, 1 - left
    left, right = max(low, left), min(high, right)
    return (left, right) if left < right else None


def check_couplings():
    for signal in range(256):
        for overlap in [False, True]:
            worlds = joint(signal, overlap)
            for i in range(8):
                successes = sum((w >> i) & 1 for w in worlds)
                if successes != (3 if signal & (1 << i) else 1):
                    raise ArithmeticError("changed forecast")
            wins = sum(any((w >> i) & 3 == 3 for i in range(0, 8, 2)) for w in worlds)
            if (wins > 2) != overlap or (overlap and wins != 4):
                raise ArithmeticError("invalid decision reversal")


if __name__ == "__main__":
    for order, safe in [("Offer", F(5, 8)), ("Demand", F(3, 8))]:
        for rows in range(1, 7):
            bounds = interval(order, rows)
            agrees = bounds is not None and bounds[0] <= safe < bounds[1]
            print(order, rows, *(bounds or ("empty", "empty")), safe, agrees)
    check_couplings()
    print("Opposite choices at matching margins in all 256 forecasts")
    print("Minimum expected probes", minimum(4, 0))
