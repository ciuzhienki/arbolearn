"""Check each training request, select on validation, and audit the exported models."""

import argparse
import gzip
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from data import HERE, NAMES, RATES, SEEDS, inputs, panels
from holdout import check_file
from positions import checksum, encode, expect
from report import table


def probabilities(example, model):
    p = example.prior
    if model is None:
        return p
    if isinstance(model, float):
        weights = [x**model for x in p]
    else:
        # Evaluate the four-by-eight rectified hidden layer in binary64.
        # The last two inputs are constant within a root.
        _, _, h, q = example.x[0]
        units = [
            (
                model[j],
                model[j + 8],
                model[j + 16] * h + model[j + 24] * q + model[j + 32],
                model[j + 40],
            )
            for j in range(8)
        ]

        def score(x, y):
            return model[48] + sum(
                d * max(0.0, a * x + b * y + c) for a, b, c, d in units
            )

        weights = [
            a * math.exp(score(x, y))
            for (x, y, _, _), a in zip(example.x, p, strict=True)
        ]
    z = math.fsum(weights)
    return [x / z for x in weights]


def gain(example, prob):
    return math.fsum(
        a * math.log(y / x)
        for a, x, y in zip(example.pi, example.prior, prob, strict=True)
    )


def exponent(valid):
    left, right = 0.0, 2.0
    for _ in range(60):
        middle = (left + right) / 2
        derivative = math.fsum(
            (q - y) * math.log(p)
            for e in valid
            for p, q, y in zip(e.prior, probabilities(e, middle), e.pi, strict=True)
        )
        if derivative < 0:
            left = middle
        else:
            right = middle
    return (left + right) / 2


def models(student, train, valid, *, audit):
    check_file("fit.sha256")
    path = student / "models.jsonl.gz"
    expect(
        (HERE / "models.sha256").read_text().strip()
        == checksum(path) + "  " + path.name,
        "training digest",
    )
    with gzip.open(path) as z:
        data = iter(map(json.loads, z))
        meta = next(data)
        expect(meta["inputs"] == checksum(HERE / "rust.sha256"), "Rust inventory")
        charges = []
        fits = {}
        max_gap = 0.0
        for s in SEEDS:
            info = next(data)
            expect(info["seed"] == s, "pair")
            if audit:
                request, counts = inputs(train, valid, s)
                expect(
                    info["request"] == sha256(encode(request)).hexdigest(),
                    "training packet",
                )
                expect(info["counts"] == counts, "charges")
            charges.append(info["counts"])
            for j, m in enumerate(NAMES):
                for rate in RATES:
                    fit = next(data)
                    expect(
                        (fit["method"], fit["seed"], fit["rate"]) == (j, s, rate),
                        "fit schedule",
                    )
                    expect(fit["rows"] == info["counts"][2], "feature count")
                    expect(
                        0 <= fit["max_error"] < 2e-6 and len(fit["weights"]) == 49,
                        "gradient",
                    )
                    if audit:
                        for e, saved in zip(valid, fit["gains"], strict=True):
                            actual = gain(e, probabilities(e, fit["weights"]))
                            expect(abs(actual - saved) < 2e-6, "export mismatch")
                            max_gap = max(max_gap, abs(actual - saved))
                    fits[m, s, rate] = fit
        expect(next(data, None) is None, "extra fit")
    if audit:
        print("maximum validation drift", max_gap)
    return fits, charges


def choose(fits, valid):
    settings = {}
    sheet = []
    for m in NAMES:
        scores = {0.0: 0.0}
        for r in RATES:
            scores[r] = fmean(x for s in SEEDS for x in fits[m, s, r]["gains"])
        settings[m] = max(scores, key=scores.get)
        for r, x in scores.items():
            sheet.append(
                {
                    "method": m,
                    "parameter": r,
                    "gain": x,
                    "chosen": int(r == settings[m]),
                }
            )
    t = exponent(valid)
    score = fmean(gain(e, probabilities(e, t)) for e in valid)
    sheet.append({"method": "power", "parameter": t, "gain": score, "chosen": 1})
    settings["power"] = t
    return settings, table(sheet)


def selected(fits, settings, m, s):
    if m == "power":
        return settings[m]
    if m == "prior" or settings[m] == 0:
        return None
    return fits[m, s, settings[m]]["weights"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    train, valid = panels(args.records)
    fits, _ = models(args.records / "student", train, valid, audit=True)
    settings, content = choose(fits, valid)
    with args.output.open("x", encoding="ascii") as f:
        f.write(content)
    print(settings)
