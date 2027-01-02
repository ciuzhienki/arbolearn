"""Balanced decision accuracy over a finite law. No optimizer, histories, or seeds."""

from math import floor, fsum, isqrt, tanh

from family import BARRIER, DELTA, STEP, TINY, soft_margin, threshold

# z = tanh(beta/2). Include both limiting policies and small positive inverse temperatures.
GRID = (0.0, *(2.0**-i for i in reversed(range(1, 13))), 0.75, 1.0)


def binomial(n, p):
    """Scale at the mode before traversing the two tails."""
    if not 0 < p < 1:
        raise ValueError("binomial parameter")
    mode = floor((n + 1) * p)
    probs = [0.0] * (n + 1)
    probs[mode] = 1.0
    odds = p / (1 - p)
    for j in range(mode, n):
        probs[j + 1] = probs[j] * (n - j) / (j + 1) * odds
    for j in range(mode, 0, -1):
        probs[j - 1] = probs[j] * j / (n - j + 1) / odds
    total = fsum(probs)
    return [v / total for v in probs]


def safe_tail(n, p, cutoff):
    """Probability of strictly more than cutoff successes."""
    row = binomial(n, p)
    return fsum(row[max(0, floor(cutoff) + 1) :])


def fixed_failure_limit(n, mixed):
    """Positive integer counts up to here cannot cross the grid at any beta."""
    a = 16 * n * max(0, 3 * mixed - n) * BARRIER.numerator
    return isqrt(a // (9 * BARRIER.denominator))


def cutoff(n, mixed, z, minimum):
    """Soft-label decision boundary on the signed count T (strict inequality)."""
    if not z:
        return n
    constant = soft_margin(0.0, mixed / n, z)
    return n * (minimum - constant) * (9 - z * z) / (6 * z)


def classify(n, delta=DELTA):
    """One fresh sign per entire n-row problem. Never infer from a revealed sign."""
    if n < 1 or not 0 < delta < 1:
        raise ValueError("sample size or effect")
    eps = float(delta)
    theta = threshold(STEP)
    fail = (1 + eps) / 2
    r = 2 * fail * (1 - fail)
    conditional = fail * fail / (1 - r)

    def pooled(boundary):
        # Across the two environments, the success probabilities are complements.
        high = safe_tail(2 * n, fail, n + boundary)
        low = safe_tail(2 * n, 1 - fail, n + boundary)
        return (1 + high - low) / 2

    def separate(p):
        return safe_tail(n, p, n / 2) ** 2

    scores = {
        "mean": pooled(0),
        "separate": (1 + separate(fail) - separate(1 - fail)) / 2,
        "affine": pooled(n * 6 * theta),
    }

    parts = {z: [] for z in (*GRID, "soft_upper", "amplified", "grouped")}
    for mixed, w in enumerate(binomial(n, r)):
        count = n - mixed
        weights = binomial(count, conditional)
        # Conditional difference across the two signs for every possible threshold.
        tails = [0.0] * (count + 2)
        for a in range(count, -1, -1):
            tails[a] = tails[a + 1] + weights[a] - weights[count - a]

        def contribution(boundary, count=count, tails=tails, w=w):
            first = max(0, min(count + 1, floor((count + boundary) / 2) + 1))
            return w * tails[first]

        for z in GRID:
            parts[z].append(contribution(cutoff(n, mixed, z, theta)))
        parts["grouped"].append(contribution(0))
        parts["soft_upper"].append(contribution(fixed_failure_limit(n, mixed)))
        edge = cutoff(n, mixed, tanh(TINY / 2), 2 * TINY * theta)
        # T is integral. Reject an ambiguous floating threshold on the reported sizes.
        if abs(edge - round(edge)) < 1e-6:
            raise ArithmeticError("amplified cutoff too close to a count")
        parts["amplified"].append(contribution(edge))
    for key, items in parts.items():
        scores[key] = (1 + fsum(items)) / 2
    scores["soft_grid"] = max(scores[z] for z in GRID)
    return scores


def main():
    columns = (
        "mean",
        "separate",
        "grouped",
        "affine",
        "soft_grid",
        "soft_upper",
        "amplified",
    )
    print("menus", *columns, sep="\t")
    for n in (1, 8, 32, 128, 512, 1024):
        values = classify(n)
        print(n, *(f"{values[k]:.8f}" for k in columns), sep="\t")


if __name__ == "__main__":
    main()
