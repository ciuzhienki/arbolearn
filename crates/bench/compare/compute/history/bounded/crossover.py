"""Post hoc diagnostics only. Keep the original fits, selection file, and stop rules intact."""

import argparse
import csv
import itertools
from pathlib import Path

import bounded as b

LOW = (1 / 16, 1 / 8, 1 / 4, 1 / 2)
OBSERVED = (0, 2, 4)
MIDPOINTS = (1, 3)
ORIGINAL = {m: 0.5 for m in b.LOSSES}


def scaled(rate, targets, binary):
    """Unit Huber applied *after* normalizing the payment. Keep the affine head."""
    a = c = 0.0
    fits = []
    for step in range(1, 33):
        slopes = []
        for x, t in zip((-1, 0, 1), targets, strict=True):
            q = 0.5 + (a + c * x) / 4
            if binary:
                g = t * max(-1.0, min(1.0, q - 1)) + (1 - t) * max(-1.0, min(1.0, q))
            else:
                g = max(-1.0, min(1.0, q - t))
            slopes.append(g)
        left, middle, right = slopes
        a -= rate * (left + middle + right) / 3
        c -= rate * (right - left) / 3
        if step in (4, 32):
            fits.append((a, c))
    return fits


def histories(n):
    """Fit all new rates once, including the old winner for a numerical check."""

    def fit(name, rate, means, binary):
        if name == "Scaled":
            return scaled(rate, means, binary)
        return b.fit(name, rate, means, binary)

    safe = {
        key: fit(*key, [float(b.SAFE)] * 3, False)
        for key in itertools.product((*b.LOSSES, "Scaled"), LOW)
    }
    for counts in itertools.product(range(n + 1), repeat=3):
        means = [k / n for k in counts]
        out = {}
        for key, known in safe.items():
            risky = fit(*key, means, True)
            out[key] = tuple(
                (u - a, v - c) for (u, v), (a, c) in zip(risky, known, strict=True)
            )
        yield counts, out


def regret(results, key, sizes):
    return b.average(
        [row for n in sizes for family in b.FAMILIES for row in results[n, family, key]]
    )[0]


def read(file):
    with (b.HERE / file).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def select(dev):
    rows = [("method", "rate", "development_regret", "expanded_choice")]
    rates = {}
    previous = read("selection.tsv")
    for m in b.LOSSES:
        values = [(rate, regret(dev, (m, rate), b.SIZES)) for rate in LOW]
        first, *rest = [row for row in previous if row["method"] == m]
        b.require(
            first["selected"] == "1" and float(first["rate"]) == ORIGINAL[m],
            "old grid minimum",
        )
        b.require(
            abs(float(first["regret"]) - values[-1][1]) <= 5.01e-10,
            "old development regret",
        )
        b.require(
            all(float(row["regret"]) > values[-1][1] + b.EPS for row in rest),
            "upper rates",
        )
        low = min(v for _, v in values)
        rates[m] = next(r for r, v in values if v <= low + b.EPS)
        rows.extend((m, r, v, int(r == rates[m])) for r, v in values)
    return rates, rows


def contrasts(gaps):
    """First differences for each factor, then the difference of differences."""
    d0, d1, s0, s1 = gaps
    return d1 - d0, s0 - d0, s1 - s0, s1 - d1, s1 - s0 - d1 + d0


def check_actions(data, keys):
    """Check the unweighted counts cited in the post hoc interpretation."""
    for n, late in ((4, 4), (8, 18)):
        positions = b.policies(n, data[n], OBSERVED, keys)
        mid = b.policies(n, data[n], MIDPOINTS, keys)
        for grid in (positions, mid):
            b.require(grid["Scaled", 0.5] == grid["Square", 0.5], "scaled decisions")
        for name in ("Link", "Square"):
            b.require(mid[name, LOW[0]] == mid["Log", LOW[0]], "small-rate decisions")
        counts = [
            sum(
                u != v
                for left, right in zip(mid["Log", 0.5], mid["Link", 0.5], strict=True)
                for u, v in zip(left[i], right[i], strict=True)
            )
            for i in (0, 1)
        ]
        b.require(counts == [0, late], "midpoint disagreements")


def summaries():
    data = {n: list(histories(n)) for n in b.SIZES}
    dev = b.evaluate(data, b.DEV, OBSERVED)
    expanded, grid = select(dev)
    # Scaled shares Huber's exact rate. Only the payment units at the clipping threshold change.
    methods = [
        (label, {**choice, "Scaled": choice["Huber"]})
        for label, choice in (("original", ORIGINAL), ("expanded", expanded))
    ]
    use = tuple(dict.fromkeys(key for _, rates in methods for key in rates.items()))
    check_actions(data, use)
    cells = (
        dev,
        b.evaluate(data, b.DEV, MIDPOINTS, use),
        b.evaluate(data, b.TEST, OBSERVED, use),
        b.evaluate(data, b.TEST, MIDPOINTS, use),
    )
    for row in read("matrix.tsv"):
        name = row["method"]
        if row["family"] == "both" and name in ORIGINAL:
            actual = regret(
                cells[-1], (name, ORIGINAL[name]), (int(row["samples"]) // 6,)
            )
            b.require(abs(float(row["mean"]) - actual) <= 5.01e-10, "old screen regret")
    rows = [
        (
            "grid",
            "samples",
            "method",
            "rate",
            "dev_seen",
            "dev_middle",
            "new_seen",
            "new_middle",
            "position_dev",
            "odds_seen",
            "position_new",
            "odds_middle",
            "interaction",
        )
    ]
    for label, rates in methods:
        for sizes in ((4,), (8,), b.SIZES):
            for key in rates.items():
                values = [regret(c, key, sizes) for c in cells]
                rows.append(
                    (
                        label,
                        6 * sizes[0] if len(sizes) == 1 else "both",
                        *key,
                        *values,
                        *contrasts(values),
                    )
                )
    return {"lower.tsv": b.format_rows(grid), "crossover.tsv": b.format_rows(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    for name, body in summaries().items():
        if args.export:
            with (args.export / name).open("x") as stream:
                stream.write(body)
        else:
            b.require((b.HERE / name).read_text() == body, name)
    print(
        "Post hoc tables generated."
        if args.export
        else "Both post hoc tables verified."
    )


if __name__ == "__main__":
    main()
