"""Replay the integer sampler and score one fixed root with the Rust worker."""

import math
import subprocess
import sys
from fractions import Fraction as F
from hashlib import sha256
from statistics import fmean
from struct import pack

from collect import HERE
from gradient import correct
from records import HIGH, LOW

sys.path.insert(0, str(HERE.parent))

# isort: split
import draw
from boards import oracle as board
from costfloor import cert
from plans import K, Tape
from positions import Q, expect, factor
from rational import estimate, winner

BLOCKS = 64
WIDTH = 64
STEPS = (0, 0.0625, 0.25, 1, 2)
METHODS = ("winner", "ticket", "fill", "ordered", "signed")
CONTROLS = ("prior", "prefix", "dense")
METRICS = (
    "policy",
    "backup",
    "worst_policy",
    "worst_backup",
    "min_y",
    "min_v",
    "max_v",
    "negative",
    "outside",
)
GAINS = tuple(f"gain{i}" for i in range(len(STEPS)))
FIELDS = METRICS + GAINS
SCALE = 10**24


def price(budget):
    return F(-(-budget.numerator * SCALE // budget.denominator), SCALE)


def controls(p, q, root, w, budget):
    total, mass = sum(p), sum(w)
    prior = [v / total for v in p]
    pi = [v / mass for v in w]
    truth = sum(a * b for a, b in zip(q, w, strict=True)) / (mass * Q)

    def metrics(y, v):
        delta = [a - b for a, b in zip(y, prior, strict=True)]
        err = math.fsum((a - b) ** 2 for a, b in zip(y, pi, strict=True))
        linear = math.fsum(a * b for a, b in zip(pi, delta, strict=True))
        val = (v - truth) ** 2
        gains = []
        for step in STEPS:
            s = math.fsum(
                a * math.expm1(step * b) for a, b in zip(prior, delta, strict=True)
            )
            gains.append(step * linear - math.log1p(s))
        return dict(
            zip(FIELDS, [err, val, err, val, min(y), v, v, 0, 0, *gains], strict=True)
        )

    order = sorted(range(len(p)), key=lambda j: (-p[j], j))

    def prefix(n):
        head = order[:n]
        pm = sum(p[i] for i in head)
        wm = sum(w[i] for i in head)
        y = prior.copy()
        for i in head:
            y[i] = (pm * w[i]) / (total * wm)
        return metrics(y, sum(w[i] * q[i] for i in head) / (wm * Q))

    n = math.floor(budget)
    mix = float(budget - n)
    left = prefix(n)
    if mix:
        right = prefix(n + 1)
        for name in FIELDS:
            if name.startswith("worst") or name == "max_v":
                left[name] = max(left[name], right[name])
            elif name.startswith("min"):
                left[name] = min(left[name], right[name])
            else:
                left[name] += mix * (right[name] - left[name])
    return {
        "prior": metrics(prior, root / Q),
        "prefix": left,
        "dense": metrics(pi, truth),
    }


def ordered(p, lists, answers):
    """Direct Euler recursion, used only to check the ordered control."""
    y = [0.0] * len(p)
    v = 0.0
    for k, row in enumerate(lists):
        known = sorted(set().union(*(r for h, r in enumerate(lists) if h != k)))
        c = fmean(answers[i][0] for i in known)
        d = fmean(answers[i][0] * answers[i][1] for i in known) / c
        known = set(known)
        m, q = zip(
            *(answers[i] if i in known else (c, d) for i in range(len(p))), strict=True
        )
        z = sum(a * b for a, b in zip(m, p, strict=True))
        b = [a * t / z for a, t in zip(m, p, strict=True)]
        base = sum(a * t for a, t in zip(b, q, strict=True))
        v += base
        scale = 1.0
        reach = 1.0
        for i in row:
            x, score = answers[i]
            r = reach * (x - m[i]) / HIGH
            y[i] += r
            scale -= r
            v += reach * (x * (score - base) - m[i] * (q[i] - base)) / HIGH
            reach *= (HIGH - x) / (HIGH - LOW)
        for i, a in enumerate(b):
            y[i] += scale * a
    return [v / K, *(a / K for a in y)]


def reference(p, packet, result, paid):
    y, v = estimate(p, LOW, HIGH, packet.lists, paid)
    ans = {i: (m, float(q)) for i, (m, q) in paid.items()}
    check = correct(p, LOW, HIGH, packet.lists, ans)
    expect(abs(check.payoff - float(v)) < 1e-11, "payoff")
    expect(
        max(abs(a - float(t)) for a, t in zip(check.signed, y, strict=True)) < 1e-11,
        "gradient",
    )
    predicted = {
        "signed": [float(v), *map(float, y)],
        "ordered": ordered(p, packet.lists, ans),
    }
    mean_m = F(sum(m for m, _ in paid.values()), len(paid))
    mean_q = sum(m * q for m, q in paid.values()) / (mean_m * len(paid))
    z = sum(a * paid.get(i, (mean_m, mean_q))[0] for i, a in enumerate(p))
    fill = [F(a * paid.get(i, (mean_m, mean_q))[0], z) for i, a in enumerate(p)]
    predicted["fill"] = [
        float(sum(x * paid.get(i, (mean_m, mean_q))[1] for i, x in enumerate(fill))),
        *map(float, fill),
    ]
    for name in ("winner", "ticket"):
        policy = [F(0)] * len(p)
        for i, row in zip(result.winners, packet.lists, strict=True):
            law = {i: F(1)} if name == "winner" else winner(LOW, HIGH, row, paid)
            expect(i in law, "impossible winner")
            for j, prob in law.items():
                policy[j] += prob / K
        predicted[name] = [
            float(sum(policy[i] * a[1] for i, a in paid.items())),
            *map(float, policy),
        ]
    return predicted


def inputs(menu, key, factors, blocks, width):
    p, q = menu.prior, menu.scores
    lo, hi = tuple(a * LOW for a in p), tuple(a * HIGH for a in p)
    buf = bytearray(pack("<III", len(p), LOW, HIGH))
    for a, b, m in zip(p, q, factors, strict=True):
        buf.extend(pack("<QiI", a, b, m))
    buf.extend(pack("<II", blocks, width))
    seed = sha256(b"gradient-packets-v1" + key).digest()
    rng = Tape(seed, "tickets", menu.game, len(menu.moves))
    predicted = None
    expected = []
    for _ in range(blocks):
        rows, tickets, longest, fallback = 0, 0, 0, 0
        for _ in range(width):
            packet = draw.plan(lo, hi, K, rng)
            weights = {i: p[i] * factors[i] for i in packet.needs}
            result = draw.evaluate(packet, weights, rng)
            if predicted is None:
                paid = {i: (factors[i], F(q[i], Q)) for i in packet.needs}
                predicted = reference(p, packet, result, paid)
            length = max(map(len, packet.lists))
            longest = max(longest, length)
            fallback += length > 64
            rows += len(packet.needs)
            tickets += packet.tickets
            for row in packet.lists:
                buf.extend(pack(f"<I{len(row)}H", len(row), *row))
            buf.extend(pack("<4H", *result.winners))
        expected.append((rows, tickets, longest, fallback))
    return buf, predicted, expected


def run(worker, data, width):
    buf, predicted, expected = data
    reply = subprocess.run([worker], input=buf, stdout=subprocess.PIPE, check=True)
    lines = iter(reply.stdout.decode("ascii").splitlines())
    gap = 0.0
    for name in METHODS:
        label, *digits = next(lines).split()
        expect(label == name, "worker order")
        errors = [
            abs(a - b) for a, b in zip(predicted[name], map(float, digits), strict=True)
        ]
        expect(all(x < 1e-11 for x in errors), name + " reference mismatch")
        gap = max(gap, *errors)
    results = {m: [] for m in METHODS}
    for j, costs in enumerate(expected):
        expect(next(lines).split() == ["block", str(j), *map(str, costs)], "charges")
        for name in METHODS:
            label, *digits = next(lines).split()
            expect(label == name, "score order")
            row = dict(zip(METRICS + GAINS[1:], map(float, digits), strict=True))
            expect(all(map(math.isfinite, row.values())), "nonfinite output")
            row[GAINS[0]] = 0.0
            for field in ("policy", "backup", "negative", "outside", *GAINS):
                row[field] /= width
            results[name].append(row)
    expect(next(lines, None) is None, "trailing worker output")
    return results, gap


def summarize(rows):
    def reduce(field):
        values = [r[field] for r in rows]
        if field.startswith("min"):
            return min(values)
        if field.startswith("worst") or field == "max_v":
            return max(values)
        return fmean(values)

    return {field: reduce(field) for field in FIELDS}


def simulate(menu, key, worker, blocks=BLOCKS, width=WIDTH):
    p, q = menu.prior, menu.scores
    audit = board.check(p, q, 1, K)
    budget = audit["queries"]
    m = tuple(factor(x, 1) for x in q)
    expect(
        (LOW, HIGH, m) == (audit["lo"], audit["hi"], audit["factors"]), "multipliers"
    )
    sims = inputs(menu, key, m, blocks, width)
    raw, gap = run(worker, sims, width)
    charges = sims[2]
    methods = controls(p, q, menu.root, audit["scores"], budget)
    expect(
        abs(methods["prefix"]["policy"] - audit["interpolated_head_mse"]) < 1e-14,
        "prefix",
    )
    expect(abs(methods["prior"]["policy"] - audit["prior_mse"]) < 1e-14, "prior")
    methods.update({method: summarize(items) for method, items in raw.items()})
    lower = tuple(a * LOW for a in p)
    cap = price(budget)
    floor = cert.lower_bound(audit["scores"], lower, cap)
    expect(floor <= audit["teacher_mse"] + 1e-14, "invalid bound")
    return {
        "id": (menu.group, menu.phase, menu.game),
        "history": sha256(pack(f"<{len(menu.moves)}H", *menu.moves)).hexdigest(),
        "methods": methods,
        "gap": gap,
        "scores": audit["scores"],
        "lower": lower,
        "floor": cert.float_down(floor),
        "price": int(cap * SCALE),
        "actions": len(p),
        "sample": audit["sample_mse"],
        "ticket": audit["teacher_mse"],
        "mixed": audit["corrected_mse"],
        "queries": fmean(x[0] for x in charges) / width,
        "tickets": fmean(x[1] for x in charges) / width,
        "longest": max(x[2] for x in charges),
        "fallback": sum(x[3] for x in charges),
        "blocks": [
            [s["policy"], s["backup"], t["backup"], *(s[field] for field in GAINS)]
            for s, t in zip(raw["signed"], raw["ticket"], strict=True)
        ],
    }
