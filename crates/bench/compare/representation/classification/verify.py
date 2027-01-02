"""Audit paired timings, archived certificates, and four saved Newton solutions."""

import csv
import hashlib
import io
import math
import random
import sys
from pathlib import Path
from statistics import median

from panel import FAILURES, fold, inputs, read, samples

INPUTS = "56723adc38b738a7fbfb70187dcbed4ec3f25dea644349661e0771d6135089ee"
TIMINGS = "f0b38440f19234af763f12a736e7030f4612c3e95980764569be79dd7191d3fe"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def certificate(case, loss, norm):
    require(math.isfinite(loss) and loss >= 0 and norm >= 0, case["case"])
    eta = norm * norm / (2 * float(case["penalty"]) * (1 + loss))
    require(eta <= 1e-12, (case["case"], "stationarity", eta))
    return eta


def audit_weights(row, values, archived):
    n, d, k = (int(row[key]) for key in ("rows", "N", "K"))
    lam = float(row["penalty"])
    w = list(map(float, values))
    require(len(w) == d * k and all(map(math.isfinite, w)), row["case"])
    grad = [[lam * v] for v in w]
    terms = [0.5 * lam * math.fsum(v * v for v in w)]
    for x, target in samples(row):
        logits = [
            math.fsum(a * b for a, b in zip(x, w[c::k], strict=True)) for c in range(k)
        ]
        gaps = [max(logits) - v for v in logits]
        e = [math.exp(-v) for v in gaps]
        total = math.fsum(e)
        peak = max(target)
        mass = fold(v / peak for v in target)
        t = [(v / peak) / mass for v in target]
        terms.append(
            math.log(total) + math.fsum(v * g for v, g in zip(t, gaps, strict=True))
        )
        for c in range(k):
            error = e[c] / total - t[c]
            for j, v in enumerate(x):
                grad[j * k + c].append(v * error)
    require(len(terms) == n + 1, row["case"])
    loss = math.fsum(terms)
    norm = math.sqrt(math.fsum(math.fsum(g) ** 2 for g in grad))
    eta = certificate(row, loss, norm)
    require(
        abs(loss - float(row["newton_loss"])) <= 2e-12 * (1 + loss),
        ("loss", row["case"]),
    )
    if archived:
        require(
            math.isclose(norm, float(row["newton_norm"]), rel_tol=1e-5, abs_tol=1e-11),
            ("norm", row["case"]),
        )
    return eta


def check_fits(cases, replay=None):
    if replay is None:
        values = [(int(r["case"]), r["weights"].split()) for r in read("weights.csv")]
    else:
        values = []
        for line in replay.read_text().splitlines():
            i, status, *w = line.split()
            require(status == "Ok", (i, status))
            values.append((int(i), w))
    ids = tuple(i for i, w in values)
    require(
        ids == FAILURES or (replay is not None and ids == tuple(range(83))),
        "fit coverage",
    )
    eta = [audit_weights(cases[i], w, replay is None) for i, w in values]
    print(
        "Replay" if replay else "Archived weights",
        len(eta),
        "max eta",
        f"{max(eta):.6g}",
    )


def check_cases(cases):
    require([int(r["case"]) for r in cases] == list(range(83)), "case coverage")
    text = io.StringIO()
    inputs(cases, text)
    require(
        hashlib.sha256(text.getvalue().encode()).hexdigest() == INPUTS, "input bytes"
    )
    gap = []
    for method in ("pr", "newton"):
        etas = []
        for i, r in enumerate(cases):
            loss, norm = r[method + "_loss"], r[method + "_norm"]
            if method == "pr" and i in FAILURES:
                require(r[method] == "NoConvergence" and loss == norm == "", i)
                continue
            require(r[method] == "Ok", i)
            etas.append(certificate(r, float(loss), float(norm)))
            if method == "pr":
                ref = float(r["newton_loss"])
                gap.append(abs(float(loss) - ref) / (1 + ref))
        print(method, len(etas), "passed, max eta", f"{max(etas):.6g}")
    require(max(gap) <= 2e-12, "solver disagreement")
    print("Largest normalized loss difference", f"{max(gap):.6g}")


def expand(cases, pairs):
    # Reconstruct every field of the original 1,660 records, including order.
    require([int(r["case"]) for r in pairs] == list(range(83)), "timing coverage")
    stream = io.StringIO()
    out = csv.writer(stream)
    out.writerow(["pair", "position", "variant", "idx", "case", "ok", "reps", "ns"])
    rng = random.Random(748)
    orders = [("old", "new"), ("new", "old")] * 5
    rng.shuffle(orders)
    for p, order in enumerate(orders):
        ids = list(range(83))
        rng.shuffle(ids)
        for pos, v in enumerate(order):
            method = "pr" if v == "old" else "newton"
            for idx, i in enumerate(ids):
                ok = 4 * int(cases[i][method] == "Ok")
                ns = int(pairs[i][f"{method}{p}"])
                require(ns > 0, (i, p, v))
                out.writerow([p, pos, v, idx, i, ok, 4, ns])
    raw = stream.getvalue().encode()
    require(hashlib.sha256(raw).hexdigest() == TIMINGS, "timing bytes")
    return raw


def summarize(cases, pairs):
    joint = [i for i, r in enumerate(cases) if r["pr"] == "Ok"]
    ratios = [
        [int(r[f"newton{p}"]) / int(r[f"pr{p}"]) for p in range(10)] for r in pairs
    ]
    for label, ids in [
        ("joint", joint),
        ("original", [i for i in joint if i < 68]),
        ("car", [i for i in joint if cases[i]["kind"] == "car"]),
        ("extra", [i for i in joint if i >= 69]),
    ]:
        old, new = (
            [sum(int(pairs[i][f"{v}{p}"]) for i in ids) / 4e6 for p in range(10)]
            for v in ("pr", "newton")
        )
        rel = [b / a for a, b in zip(old, new, strict=True)]
        medians = [median(ratios[i]) for i in ids]
        print(
            label,
            len(ids),
            "sum ms",
            round(median(old), 4),
            round(median(new), 4),
            "paired min/median/max",
            *(round(x, 5) for x in (min(rel), median(rel), max(rel))),
            "case median",
            round(median(medians), 5),
            "faster",
            sum(x < 1 for x in medians),
        )
    print(
        "All ten faster",
        sum(max(ratios[i]) < 1 for i in joint),
        "all ten slower",
        sum(min(ratios[i]) > 1 for i in joint),
    )
    for i in joint:
        if median(ratios[i]) > 1:
            print(
                i,
                "new/old",
                round(median(ratios[i]), 5),
                "slower pairs",
                sum(x > 1 for x in ratios[i]),
            )


def main():
    cases, pairs = read("cases.csv"), read("pairs.csv")
    raw = expand(cases, pairs)
    if sys.argv[1:] == ["--expand"]:
        sys.stdout.buffer.write(raw)
        return
    require(len(sys.argv) <= 2, "pass one file of Rust weights")
    check_cases(cases)
    check_fits(cases)
    if len(sys.argv) == 2:
        check_fits(cases, Path(sys.argv[1]))
    summarize(cases, pairs)


if __name__ == "__main__":
    main()
