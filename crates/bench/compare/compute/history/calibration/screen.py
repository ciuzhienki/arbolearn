# usage: python3 -BS screen.py
"""Rebuild the finite return and error table."""

import sys
from fractions import Fraction as Q

from calibration import GAP, compare, schedules


def verify(schedule, rows):
    """Check full-budget variances directly from the conditional moments."""
    n = len(schedule)
    beta = [Q(f, 2) for f in schedule]
    noise = n * (1 - GAP**2) - sum(b**2 for b in beta)
    previous = variance = ridge = 0
    for t, b in enumerate(beta, start=1):
        ridge += (b - Q(previous, t)) ** 2 + Q(variance, t**2)
        previous += b
        variance += 1 - b**2
    if rows["Ridge"].mse != (noise + ridge) / n**2:
        raise ValueError("wrong calibration variance")
    for name in ("Zero", "Raw", "Fixed", "Informed"):
        row = rows[name]
        k = row.coefficient
        extra = n * (1 + k**2 - GAP**2)
        if name == "Informed":
            extra -= 2 * k * sum(beta)
        if row.mse != extra / n**2:
            raise ValueError("wrong constant variance")
    for name, block in (("Pair", (1, -1)), ("Four", (1, -1, -1, 1))):
        extra = sum(
            sum(w * beta[i + j] for j, w in enumerate(block)) ** 2
            for i in range(0, n, len(block))
        )
        if rows[name].mse != (noise + extra) / n**2:
            raise ValueError("wrong allocation variance")


def rows():
    for n in (4, 8):
        invariant = None
        for law, schedule in schedules(n).items():
            results = compare(schedule)
            verify(schedule, results)
            if law != "Flat":
                # Replacing V with fV removes any known sequence of signs.
                values = results["Predict"], results["Exact"]
                if invariant is not None and values != invariant:
                    raise ValueError("schedule symmetry violated")
                invariant = values
            reference = results["Ridge"].accuracy
            for name, row in results.items():
                gain = reference - row.accuracy
                regret = GAP * (1 - row.accuracy)
                reward = Q(1, 2) + GAP / 2 - regret
                yield (
                    law,
                    n,
                    name,
                    "." if row.coefficient is None else row.coefficient,
                    *(
                        f"{float(x):.10f}"
                        for x in (row.accuracy, row.tie, reward, regret, row.mse)
                    ),
                    (gain > 0) - (gain < 0),
                )


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS screen.py")
    print("law\tcalls\trule\tlambda\taccuracy\ttie\treturn\tregret\tgap_mse\tridge_cmp")
    for record in rows():
        print(*record, sep="\t")
