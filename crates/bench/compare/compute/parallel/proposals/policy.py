"""Fixed root proposals use independent rollouts and labels valid as dictionary keys."""

from collections import defaultdict
from math import exp, fsum, isfinite


def serve(method, rate, b, propose, rollout):
    """Call propose() separately for each draw. Return a sparse policy on labels."""
    if method not in ("Group", "Rows", "Pair", "Twins"):
        raise ValueError("the sparse service has no access to Split")
    if type(b) is not int or b < 0 or b % 2 or not isfinite(rate) or rate < 0:
        raise ValueError("an even budget and a nonnegative rate are required")
    if not b:
        return {propose(): 1.0}
    repeat = 2 if method == "Twins" else 1
    labels = tuple(propose() for _ in range(b // repeat))
    rows = tuple(x for x in labels for _ in range(repeat))
    results = tuple(rollout(rows))
    if len(results) != b or not all(0 <= r <= 1 for r in results):
        raise ValueError("each row needs one bounded return")
    grouped = defaultdict(list)
    for label, r in zip(rows, results, strict=True):
        grouped[label].append(r)
    if method == "Pair":
        # Each row i receives sum over j != i of (1 + R_i - R_j)/(B(B-1)).
        total = fsum(results)
        return {
            key: fsum(((b - 1) - total + b * r) / (b * (b - 1)) for r in vals)
            for key, vals in grouped.items()
        }
    if method == "Rows":
        shift = max(results)
        weights = {
            k: fsum(exp(rate * (x - shift)) for x in v) for k, v in grouped.items()
        }
    else:
        means = {k: fsum(v) / len(v) for k, v in grouped.items()}
        shift = max(means.values())
        weights = {
            k: len(grouped[k]) * exp(rate * (score - shift))
            for k, score in means.items()
        }
    normalizer = fsum(weights.values())
    return {k: value / normalizer for k, value in weights.items()}
