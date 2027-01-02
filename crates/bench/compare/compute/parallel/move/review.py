"""Choose one action from fixed development menus. No network, sampling, or timing."""

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from statistics import fmean

UNIT = 10**9
K = 4
GRID = 10**50
PHASE = ("early", "middle", "late")
CANDIDATES = (
    "Returned",
    "Paid",
    "PostPaid",
    "PostTop",
    "PrefixB",
    "PriorB",
    "TailB",
    "Last",
)
ROOT = Path(__file__).resolve().parent


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def factor(q):
    """Surround the correctly rounded decimal exponential by its two neighbors."""
    with localcontext() as ctx:
        ctx.prec = 50
        x = (Decimal(q) / UNIT).exp()
        lo = round(Fraction(x.next_minus()) * 2**24)
        hi = round(Fraction(x.next_plus()) * 2**24)
    check(lo == hi, "exponential boundary")
    return lo


LOW, HIGH = factor(-UNIT), factor(UNIT)
LISTS = Fraction(K * HIGH, LOW)


def miss(rest, total):
    """The planned lists miss a set of weight total minus rest, before acceptance."""
    return Fraction(LOW * rest, LOW * rest + HIGH * (total - rest)) ** K


def bill(p):
    total = sum(p)
    terms = [1 - miss(total - x, total) for x in p]
    while len(terms) > 1:
        terms = [sum(terms[i : i + 2]) for i in range(0, len(terms), 2)]
    return terms[0]


def best(order, weights, draws, forced=()):
    """Integer law of the highest-ranked available slot. None denotes ticket lists."""
    total = left = sum(weights)
    scale = total**draws if draws is not None else None
    answer = [0] * len(weights)
    prev = GRID
    for i in order:
        left -= weights[i]
        if i in forced:
            tail = 0
        elif draws is None:
            tail = GRID * (LOW * left) ** K // (LOW * left + HIGH * (total - left)) ** K
        else:
            tail = GRID * left**draws // scale
        answer[i] = prev - tail
        if tail == 0:
            break
        prev = tail
    check(sum(answer) == GRID and min(answer) >= 0, "invalid probability")
    return answer


def mix(a, b, part):
    """Mix outcome laws with cumulative rounding. The budget uses the exact fraction."""
    check(0 <= part <= 1, "invalid mixture")
    g = part.numerator * GRID // part.denominator
    carry = 0
    out = []
    for x, y in zip(a, b, strict=True):
        v, carry = divmod(x * (GRID - g) + y * g + carry, GRID)
        out.append(v)
    check(not carry and sum(out) == GRID, "rounded mass")
    return out


def count(p, budget):
    """Interpolate independent proposal counts. Ticket payment needs at most ceil(Kb/a)."""
    if budget == 0:
        return 0, Fraction(0)
    total = sum(p)
    trial = [total - x for x in p if x]
    old = 0
    for r in range(1, math.ceil(LISTS) + 1):
        cost = len(trial) - Fraction(sum(t**r for t in trial), total**r)
        if budget <= cost:
            return r - 1, (budget - old) / (cost - old)
        old = cost
    raise ValueError("proposal cap")


def prefix(p, ranking, budget):
    """Largest affordable head with four prior fallbacks, plus a matched interpolation."""
    total = sum(p)
    extra = [Fraction(total - p[i], total) ** K for i in ranking]
    cost = len(p) - sum(extra)
    check(cost <= budget, "unaffordable fallbacks")
    for h, delta in enumerate(extra):
        if cost + delta > budget:
            return h, cost, (budget - cost) / delta
        cost += delta
    return len(p), cost, Fraction(0)


@dataclass(frozen=True)
class Rule:
    payment: Fraction
    proposals: Fraction
    waves: Fraction
    law: list[int]


def policies(p, q, *, budget=None, batch=None):
    n = len(p)
    check(n and n == len(q) and all(type(w) is int and w > 0 for w in p), "prior")
    check(all(type(x) is int and abs(x) <= UNIT for x in q), "mover score")
    prior = sorted(range(n), key=lambda i: (-p[i], i))
    top = prior[0]
    score = sorted(prior, key=lambda i: -q[i])
    s = [x * factor(y) for x, y in zip(p, q, strict=True)]
    posterior = sorted(range(n), key=lambda i: (-s[i], i))
    b = bill(p) if budget is None else budget
    check(1 <= b <= n, "ticket payment outside the legal range")
    rules = {}

    def point(i):
        return [GRID if i == j else 0 for j in range(n)]

    def put(name, cost, law, tries=0, waves=None):
        rules[name] = Rule(
            Fraction(cost),
            Fraction(tries),
            Fraction(cost > 0 if waves is None else waves),
            law,
        )

    put("Mode", 0, point(top))
    put("Dense", n, point(score[0]))
    put("TargetOne", b, best(score, s, 1), LISTS)
    put("Returned", b, best(score, s, K), LISTS)
    put("Paid", b, best(score, p, None), LISTS)
    plus = b + miss(sum(p) - p[top], sum(p))
    anchored = best(score, s, K, (top,))
    put("Returned+", plus, anchored, LISTS)
    put("Paid+", plus, best(score, p, None, (top,)), LISTS)
    extra_wave = Fraction(sum(s) - s[top], sum(s)) ** K
    put("Surface+", b + extra_wave, anchored, LISTS, waves=1 + extra_wave)
    put("PostPaid", b, best(posterior, p, None), LISTS)

    def head(h, order=score):
        chosen = set(prior[:h])
        return point(next(i for i in order if i in chosen))

    def last(h):
        if h <= 1:
            return point(top)
        forced = set(prior[: h - 1])
        return best(
            score, [w if i not in forced else 0 for i, w in enumerate(p)], 1, forced
        )

    width = int(b)
    for h in (2, 4, 8, 9, 10, 16):
        put(f"Top{h}", min(n, h), head(h))
    if batch is not None:
        check(9 <= batch <= 10 and n >= 10, "batch control domain")
        put("Batch", batch, mix(head(9), head(10), batch - 9))
    put("Floor", width, head(width))
    for name, get in (
        ("Head", head),
        ("PostTop", lambda h: head(h, posterior)),
        ("Last", last),
    ):
        law = mix(get(width), get(width + 1), b - width)
        tries = min(1, b - 1) if name == "Last" else 0
        put(name, b, law, tries)

    h, cost, extra = prefix(p, prior, b)
    left = best(score, p, K, set(prior[:h]))
    right = best(score, p, K, set(prior[: h + 1]))
    put("Prefix", cost, left, K)
    put("PrefixB", b, mix(left, right, extra), K)
    tail = list(p)
    tail[top] = 0
    for name, weights, anchor in (("PriorB", p, ()), ("TailB", tail, (top,))):
        base, portion = count(weights, b - len(anchor))
        if portion == 1:
            base += 1
            portion = Fraction(0)
        law = best(score, weights, base, anchor)
        if portion:
            law = mix(law, best(score, weights, base + 1, anchor), portion)
        put(name, b, law, base + portion)

    # Compute the posterior mode using only observable bounds until a label is paid.
    floor = (LOW * p[top], -top)
    eligible = [i for i in prior if (HIGH * p[i], -i) > floor]
    if len(eligible) == 1:
        used = paid = 0
        winner = top
    else:
        paid = len(eligible)
        winner = max(eligible, key=lambda i: (s[i], -i))
        seen = (0, 0)
        used = 0
        for i in prior:
            if seen >= (HIGH * p[i], -i):
                break
            used += 1
            seen = max(seen, (s[i], -i))
        check(-seen[1] == winner, "sequential certificate")
    check(winner == posterior[0] and used <= paid, "posterior certificate")
    put("PostWave", paid, point(winner))
    put("PostSerial", used, point(winner), waves=used)
    return rules


def menus(records):
    hashes = {}
    for row in (ROOT / "records.sha256").read_text().splitlines():
        digest, name = row.split()
        hashes[name] = digest
    check(
        len(hashes) == 4 and {p.name for p in records.iterdir()} == set(hashes),
        "inventory",
    )
    for name, digest in hashes.items():
        path = records / name
        check(path.is_file() and not path.is_symlink(), name)
        with path.open("rb") as f:
            check(
                hashlib.file_digest(f, "sha256").hexdigest() == digest,
                name + " SHA-256",
            )

    out = {}
    with gzip.open(records / "calls.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            if row["arm"] != "dense" or len(row["jobs"]) != 1:
                continue
            ((_, weights),) = row["roots"]
            (job,) = row["jobs"]
            game, phase = job["game"], row["phase"]
            key = game, phase
            check(
                key not in out and job["turn"] == (8, 97, 214)[phase] + game % 2, "root"
            )
            ids = [i for i, w in enumerate(weights) if w]
            check(
                len(weights) == 362 and ids[-1] == 361 and ids == job["ids"], "actions"
            )
            out[key] = [weights[i] for i in ids], job["q"]
    check(
        set(out) == {(g, t) for g in range(16) for t in range(3)},
        "incomplete histories",
    )
    check(sum(len(p) for p, _ in out.values()) == 12538, "coverage")
    return out


def signs(numbers):
    more = sum(x > 2e-11 for x in numbers)
    less = sum(x < -2e-11 for x in numbers)
    return f"{more}/{less}"


def analyze(p, q, **kwargs):
    rules = policies(p, q, **kwargs)
    m = p.index(max(p))
    mode = q[m]
    ceiling = max(q)
    posterior = rules["PostWave"].law.index(GRID)
    head = rules["Head"].law
    base = sum(z * x for z, x in zip(head, q, strict=True))
    for name, row in rules.items():
        w = row.law
        score = sum(z * x for z, x in zip(w, q, strict=True))
        yield (
            name,
            {
                "requests": float(row.payment),
                "rows": 2 * (1 + float(row.payment)),
                "waves": float(row.waves),
                "proposals": float(row.proposals),
                "score": score / (UNIT * GRID),
                "regret": (ceiling * GRID - score) / (UNIT * GRID),
                "hit": sum(z for z, x in zip(w, q, strict=True) if x == ceiling) / GRID,
                "map": w[posterior] / GRID,
                "switch": (GRID - w[m]) / GRID,
                "loss": sum(z for z, x in zip(w, q, strict=True) if x < mode) / GRID,
                "severe": sum(
                    z for z, x in zip(w, q, strict=True) if x + UNIT // 10 < mode
                )
                / GRID,
                "vs_mode": (score - mode * GRID) / (UNIT * GRID),
                "vs_head": (score - base) / (UNIT * GRID),
                "tv_head": sum(abs(x - y) for x, y in zip(w, head, strict=True))
                / (2 * GRID),
            },
        )


def paired(data):
    by_rule = defaultdict(dict)
    costs = {k: bill(p) for k, (p, _) in data.items()}
    floors = sum(x.numerator * GRID // x.denominator for x in costs.values())
    # Conservative lower endpoint for reporting the exact mean, within 1 / GRID.
    batch = Fraction(floors, GRID * len(costs))
    check(9 <= batch and batch + Fraction(1, GRID) < 10, "batch payment interval")
    for key, (p, q) in sorted(data.items()):
        for name, stats in analyze(p, q, budget=costs[key], batch=batch):
            by_rule[name][key] = stats
    return by_rule


def examples(data, by_rule):
    """Locate misses by Head or Batch and changes by the complete posterior mode."""
    for (game, j), (p, q) in sorted(data.items()):

        def get(name, key="score", k=(game, j)):
            return by_rule[name][k][key]

        if max(get("Head", "regret"), get("Batch", "regret")) <= 2e-11 and not get(
            "PostWave", "switch"
        ):
            continue
        rank = sorted(range(len(p)), key=lambda i, a=p: -a[i])
        yield {
            "game": game,
            "phase": PHASE[j],
            "turn": (8, 97, 214)[j] + game % 2,
            "best_rank": next(
                i for i, index in enumerate(rank, 1) if q[index] == max(q)
            ),
            "budget": get("Head", "requests"),
            **{
                name: get(name)
                for name in (
                    "Mode",
                    "Head",
                    "PrefixB",
                    "Last",
                    "PostWave",
                    "Batch",
                    "Dense",
                )
            },
        }


def summary(by_rule):
    def average(name, item):
        return fmean(values[item] for values in by_rule[name].values())

    gap = average("Mode", "regret")
    for name, items in by_rule.items():
        values = list(items.values())
        avg = {key: average(name, key) for key in values[0]}
        phase = {
            phase: fmean(v["score"] for (_, j), v in items.items() if j == t)
            for t, phase in enumerate(PHASE)
        }
        gains = [v["vs_head"] for v in values]
        up = sum(
            fmean(v["vs_head"] for (_, j), v in items.items() if j == t) > 2e-11
            for t in range(3)
        )
        histories = [fmean(items[g, j]["vs_head"] for j in range(3)) for g in range(16)]
        gate = "-"
        if name in CANDIDATES:
            check(abs(avg["requests"] - average("Head", "requests")) < 2e-11, "payment")
            gate = str(int(avg["vs_head"] >= 0.001 and up >= 2 and avg["severe"] == 0))
        yield {
            "policy": name,
            **avg,
            "closed": avg["vs_mode"] / gap if gap else 0,
            "eps_mode": avg["vs_mode"] / (2 * avg["switch"]) if avg["switch"] else 0,
            "eps_head": avg["vs_head"] / (2 * avg["tv_head"]) if avg["tv_head"] else 0,
            "worst_mode": min(v["vs_mode"] for v in values),
            "bad_roots": sum(v["vs_mode"] < -0.1 - 2e-11 for v in values),
            "vs_mode_roots": signs([v["vs_mode"] for v in values]),
            "vs_head_roots": signs(gains),
            "vs_head_games": signs(histories),
            "max_expected": max(v["requests"] for v in values),
            "omit_low": (math.fsum(histories) - max(histories)) / 15,
            "omit_high": (math.fsum(histories) - min(histories)) / 15,
            **phase,
            "gate": gate,
        }


def render(results):
    rows = list(results)

    def show(x):
        return format(x, ".10g") if isinstance(x, float) else str(x)

    lines = ["\t".join(rows[0])]
    lines.extend("\t".join(map(show, row.values())) for row in rows)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--examples", action="store_true")
    choice.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = menus(args.records)
    results = paired(data)
    if args.check:
        for table, rows in (
            ("summary.tsv", summary(results)),
            ("examples.tsv", examples(data, results)),
        ):
            check(
                render(rows).encode() == (ROOT / table).read_bytes(),
                table + " mismatch",
            )
        print("Checked four files, 48 menus, and both tables.")
    else:
        print(
            render(examples(data, results) if args.examples else summary(results)),
            end="",
        )
