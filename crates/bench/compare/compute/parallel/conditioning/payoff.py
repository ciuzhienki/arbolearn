"""Matched packet replay, physical checks, and game-level losses."""

import math
import sys
from collections import defaultdict
from hashlib import sha256
from statistics import fmean

import native
from panels import PREVIOUS

PACKETS = 1024
PHASES = ("early", "middle", "late")
PRIMARY = "rotations"
CONTROLS = ("anchor", "paired")
METHODS = (
    *native.METHODS,
    "winner",
    "ticket",
    "signed",
    "fill",
    "prior",
    "root",
    "full",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def menu(root):
    from positions import factor

    p, scores = root.prior, root.scores
    m = tuple(factor(q, 1) for q in scores)
    w = tuple(x * y for x, y in zip(p, m, strict=True))
    return p, scores, m, w


def replay(root, key, count):
    from records import HIGH, LOW

    # isort: split
    from plans import K, Tape, draw
    from positions import Q

    rng = Tape(
        sha256(b"discovery-1" + key).digest(), "tickets", root.game, len(root.moves)
    )
    p, scores, m, w = menu(root)
    lo, hi = [x * LOW for x in p], [x * HIGH for x in p]
    for _ in range(count):
        plan = draw.plan(lo, hi, K, rng)
        result = draw.evaluate(plan, {i: w[i] for i in plan.needs}, rng)
        paid = {i: (m[i], scores[i] / Q) for i in plan.needs}
        check(all(i in paid for i in result.winners), "unpaid action")
        check(result.weights == tuple(w[i] for i in result.winners), "draw score")
        yield native.encode(p, LOW, HIGH, plan.lists, paid), plan.lists, paid, result


def physical(roots):
    from records import HIGH, LOW

    # isort: split
    from positions import Q

    for root in roots:
        answers = root.sparse()["answers"]
        paid = {i: (m, q / Q) for i, (m, q) in answers.items()}
        yield root.prior, LOW, HIGH, root.lists, paid


def imputed(prior, paid):
    subtotal = sum(m for m, _ in paid.values())
    mean = math.fsum(m * q for m, q in paid.values()) / subtotal
    extra = (sum(prior) - sum(prior[i] for i in paid)) * subtotal / len(paid)
    numerator = math.fsum(prior[i] * m * q for i, (m, q) in paid.items())
    return (numerator + extra * mean) / (
        sum(prior[i] * m for i, (m, _) in paid.items()) + extra
    )


def run(job):
    root, key, exe = job
    from gradient import correct
    from records import HIGH, LOW

    # isort: split
    from positions import Q

    if str(PREVIOUS) not in sys.path:
        sys.path.append(str(PREVIOUS))
    from bounded.floor import solve

    p, scores, m, _ = menu(root)
    bounds = solve(p, scores, m, LOW, HIGH, 4)
    target = float(bounds.mean / Q)
    prior = sum(a * b for a, b in zip(p, scores, strict=True)) / (Q * sum(p))
    examples = list(replay(root, key, PACKETS))
    response = native.estimates(exe, [case[0] for case in examples])
    errors = defaultdict(list)
    outside = defaultdict(int)
    escapes = defaultdict(int)
    excess = dict.fromkeys(CONTROLS, (-math.inf, -1))
    sizes, widths = [], []
    for j, ((_, rows, paid, exact), values) in enumerate(
        zip(examples, response, strict=True)
    ):
        labels = [q for _, q in paid.values()]
        minimum, maximum = min(labels), max(labels)
        sizes.append(exact.tickets)
        widths.append(len(paid))
        values.update(
            winner=fmean(paid[i][1] for i in exact.winners),
            ticket=math.fsum(paid[i][1] * v for i, v in exact.teacher.items()),
            signed=correct(p, LOW, HIGH, rows, paid).payoff,
            fill=imputed(p, paid),
            prior=prior,
            root=root.root / Q,
            full=target,
        )
        check(tuple(values) == METHODS, "method order")
        for name, value in values.items():
            check(math.isfinite(value), "nonfinite payoff")
            if name not in ("prior", "root", "full"):
                miss = not minimum - 1e-11 <= value <= maximum + 1e-11
                check(name == "signed" or not miss, "outside paid range")
                outside[name] += miss
            escapes[name] += abs(value) > 1 + 1e-11
            errors[name].append(value - target)
        for name in CONTROLS:
            gain = errors[PRIMARY][-1] ** 2 - errors[name][-1] ** 2
            if gain > excess[name][0]:
                excess[name] = gain, j
    row = {
        "group": root.group,
        "game": root.game,
        "phase": PHASES[root.phase],
        "turn": len(root.moves),
        "tickets": sum(sizes),
        "longest": max(sizes),
        "labels": sum(widths),
        "largest": max(widths),
        "small": sum(d <= 8 for d in widths),
        "dense": len(p),
        "biased_floor": float(bounds.biased / Q**2),
        "unbiased_floor": float(bounds.unbiased / Q**2),
        "winner_risk": float(bounds.winners / Q**2),
        "excess": excess,
    }
    for name, data in errors.items():
        row[name] = {
            "loss": fmean(x * x for x in data),
            "mean": fmean(data),
            "worst": max(map(abs, data)),
            "index": max(range(PACKETS), key=lambda j: abs(data[j])),
            "paid": outside[name],
            "global": escapes[name],
        }
    return row
