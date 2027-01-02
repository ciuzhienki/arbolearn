"""Enumerate bounded payment histories. Run from any directory to check the tables."""

import argparse
import hashlib
import itertools
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOSSES = ("Log", "Link", "Square", "Huber")
RATES = (0.5, 1, 2, 4)
TABLES = ("Pool", "Local", "OLS")
SIZES = (4, 8)
DEV = (F(1, 8), F(3, 4), F(3))
TEST = (F(1, 4), F(1), F(4))
FAMILIES = ("affine", "odds")
SAFE = F(3, 4)
EPS = 1e-12


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def gradient(name, z, t, binary):
    """Derivative per observed payment, averaged after clipping in Huber."""
    q = 0.5 + z / 4
    if name == "Huber":

        def clip(e):
            return min(1 / 3, max(-1 / 3, e))

        return t * clip(q - 1) + (1 - t) * clip(q) if binary else clip(q - t)
    if name == "Square":
        return q - t
    p = 1 / (1 + math.exp(-z))
    return p - t if name == "Log" else 4 * p * (1 - p) * (p - t)


def fit(name, rate, targets, binary):
    """Fit an intercept and slope using either one coordinate or the symmetric grid."""
    b = a = 0.0
    result = []
    for i in range(1, 33):
        if len(targets) == 1:
            b -= rate * gradient(name, b, targets[0], binary)
        else:
            left = gradient(name, b - a, targets[0], binary)
            middle = gradient(name, b, targets[1], binary)
            right = gradient(name, b + a, targets[2], binary)
            b -= rate * ((left + middle) + right) / 3
            a -= rate * (right - left) / 3
        if i in (4, 32):
            result.append((b, a))
    return tuple(result)


def weights(n, p):
    """Integer binomial numerators with a common denominator."""
    a, b = p.numerator, p.denominator
    out = [math.comb(n, k) * a**k * (b - a) ** (n - k) for k in range(n + 1)]
    require(sum(out) == b**n, "binomial mass")
    return out


def single():
    out = [
        (
            "per_action",
            "method",
            "early_risky",
            "late_risky",
            "early_regret",
            "late_regret",
        )
    ]
    p, threshold = F(9, 10), F(14, 15)
    for n, name in itertools.product((8, 32), LOSSES):
        safe = fit(name, 2, [float(threshold)], False)
        bad = [0, 0]
        for k, w in enumerate(weights(n, p)):
            risky = fit(name, 2, [k / n], True)
            for i in range(2):
                take = risky[i][0] - safe[i][0] > EPS
                if name != "Huber":
                    require(take == (F(k, n) > threshold), "independent ordering")
                bad[i] += w * take
        rates = [F(v, p.denominator**n) for v in bad]
        out.append((n, name, *rates, *(r * (threshold - p) for r in rates)))
    return out


def law(b, family):
    odds = [b * 2**i for i in range(5)]
    p = tuple(x / (1 + x) for x in odds)
    if family == "odds":
        return p
    return tuple(p[0] + F(i, 4) * (p[4] - p[0]) for i in range(5))


def histories(n):
    """Cache fitted differences to reweight the same count triples under every law."""
    deterministic = {
        key: fit(*key, [float(SAFE)] * 3, False)
        for key in itertools.product(LOSSES, RATES)
    }
    data = []
    for counts in itertools.product(range(n + 1), repeat=3):
        targets = [k / n for k in counts]
        fits = {}
        for key, reference in deterministic.items():
            y = fit(*key, targets, True)
            fits[key] = tuple(
                (u - b, v - a) for (u, v), (b, a) in zip(y, reference, strict=True)
            )
        data.append((counts, fits))
    return data


def policies(n, data, locations, chosen):
    """Encode each decision tuple only at the locations allowed in this phase."""
    out = defaultdict(list)
    for counts, fits in data:
        means = [F(k, n) for k in counts]
        average = sum(means) / 3
        direct = {
            "Pool": [average] * 5,
            "Local": [
                means[0],
                (means[0] + means[1]) / 2,
                means[1],
                (means[1] + means[2]) / 2,
                means[2],
            ],
            "OLS": [average + F(i - 2, 4) * (means[2] - means[0]) for i in range(5)],
        }
        for name, values in direct.items():
            out[name, 0].append((tuple(values[i] > SAFE for i in locations),) * 2)
        for key in chosen or fits:
            out[key].append(
                tuple(
                    tuple(b + a * (i - 2) / 2 > EPS for i in locations)
                    for b, a in fits[key]
                )
            )
    return out


def measures(p, locations, pairs, mass):
    """Exact conditional regret, tails, and drift. Only standard deviations need square roots."""

    def regret(actions):
        return F(
            sum(
                abs(p[i] - SAFE)
                for i, a in zip(locations, actions, strict=True)
                if a != (p[i] > SAFE)
            ),
            len(locations),
        )

    freq = Counter()
    for pair, w in zip(pairs, mass, strict=True):
        freq[pair] += w
    denom = sum(mass)
    terms = []
    for (early, late), count in freq.items():
        r, q = regret(early), regret(late)
        terms.append(
            (
                count,
                r,
                q,
                r * r,
                q * q,
                int(r >= F(1, 40)),
                int(q >= F(1, 40)),
                abs(q - r),
            )
        )
    a, b, c, d, e, f, g = (
        F(sum(row[0] * row[i] for row in terms), denom) for i in range(1, 8)
    )
    sd = (math.sqrt(c - a * a) + math.sqrt(d - b * b)) / 2
    return (float((a + b) / 2), float(a), float(b), sd, float((e + f) / 2), float(g))


def evaluate(data, levels, locations, chosen=()):
    result = defaultdict(list)
    for n, rows in data.items():
        table = policies(n, rows, locations, chosen)
        for family, b in itertools.product(FAMILIES, levels):
            p = law(b, family)
            hist = [weights(n, x) for x in p[::2]]
            mass = [
                math.prod(v[j] for v, j in zip(hist, k, strict=True)) for k, _ in rows
            ]
            require(
                sum(mass) == math.prod(x.denominator**n for x in p[::2]), "joint mass"
            )
            for key, pairs in table.items():
                result[n, family, key].append(measures(p, locations, pairs, mass))
    return result


def average(rows):
    return tuple(math.fsum(col) / len(rows) for col in zip(*rows, strict=True))


def tune(dev):
    selected = {}
    rows = [("method", "rate", "regret", "selected")]
    for name in (*LOSSES, "Table"):
        keys = (
            [(m, 0) for m in TABLES] if name == "Table" else [(name, v) for v in RATES]
        )
        values = [
            (
                key,
                average(
                    [
                        row
                        for n, family in itertools.product(SIZES, FAMILIES)
                        for row in dev[n, family, key]
                    ]
                )[0],
            )
            for key in keys
        ]
        low = min(score for _, score in values)
        selected[name] = next(k for k, v in values if v <= low + EPS)
        rows.extend((*k, v, int(k == selected[name])) for k, v in values)
    return selected, rows


def gate(values, table):
    a = values["Log"]
    controls = [values[m] for m in ("Link", "Square", "Huber", table)]
    gains = [c[0] - a[0] for c in controls]
    least = min(c[i] - a[i] for i in (1, 2) for c in controls)
    sd, tail, change = [a[i] - values["Link"][i] for i in (3, 4, 5)]
    passed = (
        min(gains) >= 0.001 - EPS
        and least >= -EPS
        and max(sd, change, tail - 0.01) <= EPS
    )
    return (*gains, least, sd, tail, change, int(passed))


def format_rows(rows):
    return "".join(
        "\t".join(
            f"{float(x):.9f}" if isinstance(x, (F, float)) else str(x) for x in row
        )
        + "\n"
        for row in rows
    )


def summaries():
    data = {n: histories(n) for n in SIZES}
    chosen, selection = tune(evaluate(data, DEV, (0, 2, 4)))
    table = chosen.pop("Table")[0]
    chosen["Free"] = ("Log", 2)
    grid = tuple(dict.fromkeys(chosen.values()))
    results = evaluate(data, TEST, (1, 3), grid)
    chosen.update({m: (m, 0) for m in TABLES})
    reports = [
        (
            "samples",
            "family",
            "method",
            "rate",
            "mean",
            "early",
            "late",
            "sd",
            "severe",
            "drift",
        )
    ]
    gates = [
        (
            "samples",
            "table",
            "link_gain",
            "square_gain",
            "huber_gain",
            "table_gain",
            "min_stop_gain",
            "sd_excess",
            "severe_excess",
            "drift_excess",
            "pass",
        )
    ]
    for n, family in itertools.product(SIZES, (*FAMILIES, "both")):
        families = FAMILIES if family == "both" else (family,)
        values = {}
        for m, k in chosen.items():
            values[m] = average([row for f in families for row in results[n, f, k]])
            reports.append((6 * n, family, m, k[1], *values[m]))
        if family == "both":
            gates.append((6 * n, table, *gate(values, table)))
    return {
        name + ".tsv": format_rows(rows)
        for name, rows in (
            ("single", single()),
            ("selection", selection),
            ("matrix", reports),
            ("decision", gates),
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    for filename in ("protocol.sha256", "source.sha256"):
        for line in (HERE / filename).read_text().splitlines():
            digest, name = line.split("  ")
            require(
                hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
            )
    for name, result in summaries().items():
        if args.export:
            with (args.export / name).open("x") as f:
                f.write(result)
        else:
            require(result == (HERE / name).read_text(), name)
    print("Tables generated." if args.export else "All four tables verified.")


if __name__ == "__main__":
    main()
