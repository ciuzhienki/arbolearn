"""Rank actions using only an observed prefix and a table fitted on earlier pools."""

from bisect import bisect_right
from fractions import Fraction
from typing import NamedTuple

import ledger
from actions import sufficient
from frames import CHECKS
from measure import render

SIZES = (0, *CHECKS)
CAPS = (8192, 16384)
QUOTAS = CHECKS[1:]
TUNED = ("quota", "sorted")
PRIMARY = ("stage", "slot", "round", "quota")
ALL = ("evidence", *PRIMARY, "sorted")


def band(observed):
    """Compare to −1, 0, 1, and 2 without taking a square root."""
    h = observed.counts
    ss = 4 * (h[2] + h[6]) + h[1] + h[3] + h[5] + h[7]
    gain = observed.net
    if gain < 0:
        return int(gain * gain <= ss)
    if gain == 0 or gain * gain < ss:
        return 2
    return 3 if gain * gain < 4 * ss else 4


def close(checks):
    return next((k for k, x in enumerate(checks) if sufficient(x)), len(checks))


def train(totals, game):
    """At each still open stage, label all remaining stopping options."""
    checks = game.checks
    hit = close(checks)
    for k, _ in enumerate(checks[: hit + 1]):
        previous = checks[k - 1] if k else None
        used = previous.steps if previous else 0
        for j in range(k, len(CHECKS)):
            charge = checks[min(hit, j)].steps - used
            gain = game.audits[0].first.net if hit <= j else 0
            for b in (-1, band(previous)) if previous else (-1,):
                totals[k, b, j + 1].update(
                    count=1, accepted=int(hit <= j), net=gain, moves=charge
                )


def freeze(totals):
    rows = []
    scores = {}
    for k in range(len(CHECKS)):
        for b in range(-1, 5) if k else (-1,):
            best = None
            for end in range(k + 1, len(SIZES)):
                stage = totals[k, -1, end]
                cell = totals[k, b, end]
                n = stage["count"]
                ledger.require(n > 0 and stage["moves"] > 0, "empty training stage")
                extra = 0 if b == -1 else 32
                net = n * cell["net"] + extra * stage["net"]
                moves = n * cell["moves"] + extra * stage["moves"]
                value = Fraction(net, 1024 * moves)
                best = value if best is None else max(best, value)
                scores[k, b, end] = best
                rows.append(
                    (
                        k,
                        b,
                        SIZES[end],
                        cell["count"],
                        cell["accepted"],
                        cell["net"],
                        cell["moves"],
                        best.numerator,
                        best.denominator,
                    )
                )
    rank = {x: i for i, x in enumerate(sorted(set(scores.values())))}
    return {k: rank[x] for k, x in scores.items()}, render(
        "stage bin pairs count accepted net moves numerator denominator", rows
    )


class State(NamedTuple):
    gap: int
    stage: int = 0
    bucket: int = -1


def choose(opened, name, quota, balance, ranks):
    """No game object, unseen check, or audit reaches this function."""

    def key(i):
        gap, k, b = opened[i]
        if name == "slot":
            return (i,)
        if name == "round":
            return k, i
        if name in TUNED:
            return SIZES[k] >= quota, gap if name == "sorted" else 0, i
        end = bisect_right(SIZES, SIZES[k] + balance // 53) - 1
        if end == k:
            return 1, SIZES[k + 1] - SIZES[k], gap, i
        return 0, -ranks[k, b, end], gap, i

    return min(opened, key=key)


class Charge(NamedTuple):
    mask: int
    moves: int
    partial: int
    pairs: int
    low: int
    high: int
    trace: list


def play(paths, name, cap, ranks, quota=0):
    ledger.require(name in ALL and (name not in TUNED or quota in QUOTAS), "policy")
    opened = {i: State(gap) for i, (gap, checks) in enumerate(paths) if checks}
    mask = used = partial = pairs = elapsed = extra = 0
    trace = []
    while opened and used < cap:
        i = choose(opened, name, quota, cap - used, ranks)
        gap, k, b = opened[i]
        checks = paths[i][1]
        x = checks[k]
        charge = x.steps - (checks[k - 1].steps if k else 0)
        time = x.ns - (checks[k - 1].ns if k else 0)
        rival = int(len(opened) > 1)
        if charge > cap - used:
            partial = cap - used
            used = cap
            extra = time
            trace.append((i, k, b, rival, -1))
            break
        used += charge
        elapsed += time
        pairs += SIZES[k + 1] - SIZES[k]
        hit = sufficient(x)
        trace.append((i, k, b, rival, int(hit)))
        if hit:
            mask |= 1 << i
        if hit or k + 1 == len(CHECKS):
            del opened[i]
        else:
            opened[i] = State(gap, k + 1, band(x) if name == "evidence" else -1)
    return Charge(mask, used, partial, pairs, elapsed, elapsed + extra, trace)


def demand(paths):
    moves = 0
    for _, checks in paths:
        if checks:
            moves += checks[min(close(checks), len(CHECKS) - 1)].steps
    return moves
