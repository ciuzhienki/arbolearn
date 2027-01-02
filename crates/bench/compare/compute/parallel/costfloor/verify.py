"""Independently verify the query bounds and the 224 values in matrix.tsv."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path

if not __debug__:
    raise SystemExit("Verification requires Python assertions. Run without -O or -OO.")

SOURCE = Path(__file__).resolve().parent
# The D and G grids round rates and losses separately.
D = 1 << 120
G = D * D
Q = 10**9
phases = [[(i, g) for g in range(16)] for i in range(3)]
groups = [*phases, [key for block in phases for key in block]]


def records(folder):
    """Authenticate all four inputs before reading the two single-root data sources."""
    job = {}
    names = {"session.json", "games.jsonl.gz", "calls.jsonl.gz", "device.csv"}
    for line in (SOURCE / "records.sha256").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if name not in names:
            raise ValueError(f"Unexpected or duplicate input name: {name}")
        names.remove(name)
        with (folder / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {name}")
    if names:
        raise ValueError(f"Missing names in records.sha256: {sorted(names)}")
    with gzip.open(folder / "games.jsonl.gz") as z:
        seen = {
            (g, t): (v, p)
            for g, t, v, p, _ in map(json.loads, z)
            if t in (8 + g % 2, 97 + g % 2, 214 + g % 2)
        }
    assert len(seen) == 48
    with gzip.open(folder / "calls.jsonl.gz") as z:
        for c in map(json.loads, z):
            if len(c["jobs"]) != 1:
                continue
            j = c["jobs"][0]
            assert c["arm"] in {"dense", "tickets", "prefix"}
            h, g, a = c["phase"], j["game"], c["arm"][0]
            t = (8, 97, 214)[h] + g % 2
            assert t == j["turn"] and tuple(c["roots"][0]) == seen[g, t]
            assert (h, g, a) not in job
            ii = j["ids"]
            assert ii == sorted(set(ii)) and len(ii) == len(j["q"])
            assert all(abs(q) <= Q for q in j["q"])
            if a == "d":
                assert ii == [i for i, p in enumerate(seen[g, t][1]) if p]
                j["prior"] = [seen[g, t][1][i] for i in ii]
                assert min(j["prior"]) > 0
            job[h, g, a] = j
    assert job.keys() == {(h, g, arm) for h, g in groups[-1] for arm in "dtp"}
    return job


@lru_cache(None)
def factor(q, beta):
    with localcontext() as ctx:
        ctx.prec = 60
        z = (Decimal(q) * beta / Q).exp() * (1 << 24)
        assert abs(abs(z - round(z)) - Decimal(".5")) > Decimal("1e-42")
        return round(z)


def up(a, b):
    return -(-a // b)


def budget(p, P, lo, hi, k):
    """Outward-rounded rational inclusion sums."""
    lower = upper = 0
    for z in p:
        base = lo * (P - z)
        den = (base + hi * z) ** k
        numer = (den - base**k) * G
        lower += numer // den
        upper += up(numer, den)
    return lower, upper


@dataclass(slots=True)
class Atom:
    w: int
    W: int
    l: int
    a: float
    c: float
    delta: float


def atom(w, W, l):
    r = W - w + l
    a = (w - l) * (W - w)
    return Atom(w, W, l, a / (W * r), l / r, a / (w * r))


def prefix(p, w, P, W, count):
    head = sum(w[:count]) or 1
    prior = sum(p[:count])
    res = sum(
        ((x * prior if i < count else z * head) * W - x * P * head) ** 2
        for i, (x, z) in enumerate(zip(w, p, strict=True))
    )
    den = (P * W * head) ** 2
    return res * G // den, up(res * G, den)


def menu(job, h, g, beta, k):
    dense = job[h, g, "d"]
    v, scores = dense["prior"], dense["q"]
    seq = sorted(range(len(v)), key=lambda j: -v[j])
    p = [v[i] for i in seq]
    m = [factor(scores[i], beta) for i in seq]
    w = [x * y for x, y in zip(p, m, strict=True)]
    n, P, W = len(v), sum(p), sum(w)
    lo, hi = factor(-Q, beta), factor(Q, beta)
    b0, b1 = budget(p, P, lo, hi, k)
    j = b0 // G
    assert j == b1 // G and j < n
    u, v0 = prefix(p, w, P, W, j), prefix(p, w, P, W, j + 1)
    err = [
        (G - r) * x + r * y
        for r in (b0 % G, b1 % G)
        for x, y in zip(u, v0, strict=True)
    ]
    e0, e1 = min(err) // G, up(max(err), G)
    assert e1 - e0 <= n + 3
    # Charge the k backup draws when finding the scored prefix.
    H, scale = 0, P**k
    missed = [(P - z) ** k for z in p]
    charge = n * scale - sum(missed)
    while H < n and (charge + missed[H]) * G <= b0 * scale:
        charge += missed[H]
        H += 1
    assert H == n or (charge + missed[H]) * G > b1 * scale
    assert charge * G <= b0 * scale
    vals = [atom(x, W, lo * z) for x, z in zip(w, p, strict=True)]
    d2 = prefix(p, w, P, W, 0)[1]
    # The support-only optimum clips a scale multiple of target probability.
    w2 = sum(x * x for x in w)
    rem, cap, tail = W, b1, w2
    for x in sorted(w, reverse=True):
        if x * cap <= rem * G:
            break
        rem -= x
        cap -= G
        tail -= x * x
    support = (rem * rem * G - tail * cap) * G // (W * W * cap)
    rD = P * hi * (hi - lo) - sum(x * (hi - y) ** 2 for x, y in zip(p, m))
    rN = P * lo * (hi - lo) + sum(x * (y - lo) ** 2 for x, y in zip(p, m))
    cross = sum(x * t * (y - lo) * (hi - y) for x, t, y in zip(p, w, m))
    total = W * (W * rN + 2 * cross) - w2 * rD
    account = {
        "budget": b1,
        "interpolated": e1,
        "scored": prefix(p, w, P, W, H)[1],
        "prior": d2,
        "support": support,
        "indicator": up((W * W - w2) * G, k * W * W),
        "signed": up((n * G - b0) * d2, b0),
        "ticket": up(total * G, rD * W * W * k),
    }
    if (beta, k) == (1, 4):
        orig = dense["ids"]
        paid = job[h, g, "p"]["ids"]
        assert {orig[i] for i in seq[:H]} <= set(paid)
        account.update(
            ticket_paid=len(job[h, g, "t"]["ids"]) * G, prefix_paid=len(paid) * G
        )
    return vals, account, b0, e0


def solve_d(a, c, delta, lam):
    # Convex, increasing phi = d² (lambda + (c/(1-d))²) - a².
    # Start from an upper bracket and descend monotonically in exact arithmetic.
    d = min(delta, a / math.sqrt(lam + c * c))
    for _ in range(22):
        h = 1 - d
        cc = (c / h) ** 2
        step = (d * d * (lam + cc) - a * a) / (2 * d * (lam + cc / h))
        d -= step
        if abs(step) <= 4e-16 * d:
            break
    return d


def solve(rows, target, inverse=False):
    if not inverse and target >= math.fsum(r.delta for r in rows):
        return 0, (), ()
    # Search the multiplier in log scale with derivative d(cost)/d(log x).
    if inverse:
        x = math.sqrt(target / (0.1 * len(rows)))
    else:
        x = math.fsum(r.a for r in rows) / target
    lo, hi = 0.0, math.inf
    for _ in range(55):
        lam = x * x
        ds = []
        ss = 0.0
        grad = 0.0
        for r in rows:
            d = solve_d(r.a, r.c, r.delta, lam)
            ds.append(d)
            z = 1 - d
            grad += d * lam / (lam + r.c * r.c / (z * z * z))
            if inverse:
                t = lam / (r.a / d + r.c / z)
                ss += d * z * t * t
            else:
                ss += d
        if abs(ss - target) <= 3e-13 * target:
            break
        shift = (target - ss) / (lam * grad) if inverse else (ss - target) / grad
        if shift > 0:
            lo = x
        else:
            hi = x
        trial = x * math.exp(min(2.0, max(-2.0, shift)))
        if trial <= lo or trial >= hi:
            trial = (lo + hi) / 2
        x = trial
    else:
        raise ArithmeticError((target, ss, lo, hi))
    ts = [lam / (r.a / d + r.c / (1 - d)) for r, d in zip(rows, ds, strict=True)]
    return x, ds, ts


def dual(rows, x, ts):
    # Work in units of 1/G. Each t >= 0 certifies a global quadratic lower bound.
    X = round(D * x)
    L = X * X
    H = 0
    for r, t in zip(rows, ts, strict=True):
        w, W, l = r.w, r.W, r.l
        T = round(D * t)
        if T == 0:
            continue
        assert T > 0
        a = (w - l) * (W - w)
        u = 2 * T * D * a // (W * (W - w + l))
        v = max(0, 2 * w * T * D + W * (T * T - L))
        H += max(0, u - up(v * v, 4 * T * T * W * W))
    return H, L


def cost(r, J):
    assert 0 < J <= D
    w, W, l = r.w, r.W, r.l
    z = W - w + l
    s = (w - l) * (W - w) * D - w * z * J
    return up(s * s * G, (W * z) ** 2 * J * (D - J)) if s > 0 else 0


def feasible_inverse(rows, feasible, e0):
    # Correct the largest term exactly by an integer binary search.
    terms = [cost(r, j) for r, j in zip(rows, feasible, strict=True)]
    i = max(range(len(rows)), key=terms.__getitem__)
    residual = e0 - (sum(terms) - terms[i])
    assert residual >= 0
    lo, hi = 0, D
    while hi - lo > 1:
        m = (lo + hi) // 2
        if cost(rows[i], m) <= residual:
            hi = m
        else:
            lo = m
    feasible[i] = hi
    assert cost(rows[i], hi) <= residual
    return sum(feasible) * D


def certify(allrows, b0, b1, e0, e1, inverse=False):
    rows = [r for r in allrows if r.delta > 0]
    goal = e0 if inverse else b0
    x, ds, ts = solve(rows, goal / G, inverse)
    if x == 0:
        assert not inverse
        # Explicit feasible allocation if all deltas are fully funded.
        assert (
            sum(
                up((r.w - r.l) * (r.W - r.w) * D, r.w * (r.W - r.w + r.l)) for r in rows
            )
            * D
            <= b0
        )
        return 0, 0
    H, L = dual(rows, x, ts)
    feasible = [int(d * D) for d in ds]
    if inverse:
        lower = max(0, (H - e1) * G // L)
        upper = feasible_inverse(rows, feasible, e0)
    else:
        lower = max(0, H - up(L * b1, G))
        excess = max(0, sum(feasible) - b0 // D)
        if excess:
            i = max(range(len(ds)), key=ds.__getitem__)
            feasible[i] -= excess
        assert sum(feasible) * D <= b0
        upper = sum(cost(r, j) for r, j in zip(rows, feasible, strict=True))
    assert lower <= upper
    return lower, upper


def calculate(job, beta, k):
    menus = {}
    for key in groups[-1]:
        rows, acc, b0, e0 = menu(job, *key, beta, k)
        lo, hi = certify(rows, b0, acc["budget"], e0, acc["interpolated"])
        assert lo > acc["interpolated"] or hi <= e0
        acc.update(
            single=lo, single_hi=hi, individual_wins=int(lo > acc["interpolated"]) * G
        )
        menus[key] = rows, acc, b0, e0
    out = {}
    for label, keys in zip(("early", "middle", "late", "all"), groups, strict=True):
        n = len(keys)
        data = [menus[key] for key in keys]
        account = {name: sum(z[1][name] for z in data) for name in data[0][1]}
        b0, e0 = sum(z[2] for z in data), sum(z[3] for z in data)
        allrows = [r for z in data for r in z[0]]
        args = allrows, b0, account["budget"], e0, account["interpolated"]
        pooled, pooled_hi = certify(*args)
        demand, demand_hi = certify(*args, inverse=True)
        assert pooled <= account["single_hi"]
        account.update(
            pooled=pooled,
            pooled_hi=pooled_hi,
            demand=demand,
            demand_hi=demand_hi,
            budget_lo=b0,
            interpolated_lo=e0,
        )
        out[beta, k, label] = format_row(n, account)
        print(
            beta,
            k,
            label,
            *(
                f"{key}={out[beta, k, label][key]}"
                for key in (
                    "budget_up",
                    "prefix_up",
                    "floor_down",
                    "pooled_down",
                    "necessary_down",
                    "root_gaps",
                )
            ),
            "gaps",
            *(
                f"{(account[a + '_hi'] - account[a]) / (n * G):.3g}"
                for a in ("single", "pooled", "demand")
            ),
            flush=True,
        )
        if label == "all" and (beta, k) == (1, 4):
            print(
                "Realized successor rows and scored prefix MSE",
                account["ticket_paid"] // G,
                account["prefix_paid"] // G,
                account["scored"] / (n * G),
            )
    return out


def format_row(n, a):
    scale = 10**11
    den = n * G
    out = {"roots": n, "root_gaps": a["individual_wins"] // G}
    pairs = {
        "budget_up": "budget",
        "prefix_up": "interpolated",
        "floor_down": "single",
        "pooled_down": "pooled",
        "necessary_down": "demand",
    }
    for field, name in pairs.items():
        if field.endswith("up"):
            y = up(a[name] * scale, den)
            assert y == up(a[name + "_lo"] * scale, den)
        else:
            y = a[name] * scale // den
            assert y == a[name + "_hi"] * scale // den
        out[field] = f"{y // scale}.{y % scale:011d}"
    for key, name in [("blocked", "single"), ("pooled_blocked", "pooled")]:
        out[key] = int(a[name] > a["interpolated"])
        assert out[key] or a[name + "_hi"] <= a["interpolated_lo"]
    for key in ["prior", "sample", "ticket", "signed", "support"]:
        out[key] = format(a["indicator" if key == "sample" else key] / den, ".9g")
    return out


def compare(data):
    found = set()
    count = 0
    with (SOURCE / "matrix.tsv").open(encoding="ascii", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        fields = reader.fieldnames
        assert fields and len(fields) == len(set(fields)) == 17
        for row in reader:
            key = int(row.pop("beta")), int(row.pop("k")), row.pop("phase")
            assert key not in found and row.keys() == data[key].keys()
            found.add(key)
            for field, value in data[key].items():
                assert Decimal(value) == Decimal(row[field]), (
                    key,
                    field,
                    value,
                    row[field],
                )
                count += 1
    assert found == data.keys() and len(found) == 16 and count == 224
    print("Compared", count, "values on", len(found), "rows")


def tests():
    # Two identical coordinates give a closed-form optimum at d=1/4.
    row = atom(2, 4, 1)
    pair = [row, row]
    small, large = G // 54, up(G, 54)
    a, b = certify(pair, G // 2, G // 2, small, large)
    assert a * 54 <= G <= b * 54 and (b - a) * 10**24 < G
    a, b = certify(pair, G // 2, G // 2, small, large, inverse=True)
    assert a * 2 <= G <= b * 2 and (b - a) * 10**24 < G
    assert certify(pair, G, G, small, large) == (0, 0)
    assert cost(row, D) == cost(row, D // 2) == 0
    assert cost(atom(4, 4, 1), D // 2) == cost(atom(4, 5, 4), D // 2) == 0
    # Raising one low score also limits the other coordinate on a miss.
    a, b = factor(-Q, 1), factor(Q, 1)
    assert b > 3 * a
    print("Two-action high-end counterexample", (b - 3 * a) ** 2 / (4 * (a + b) ** 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--records",
        type=Path,
        metavar="DIR",
        help="directory holding the four board records",
    )
    mode.add_argument(
        "--self-test", action="store_true", help="run only the synthetic checks"
    )
    args = parser.parse_args()
    tests()
    if args.self_test:
        print("Synthetic checks passed")
        return
    job = records(args.records)
    result = {}
    for settings in [(1, 4), (1, 1), (4, 1), (4, 4)]:
        result.update(calculate(job, *settings))
    compare(result)


if __name__ == "__main__":
    main()
