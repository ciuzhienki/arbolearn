"""Integrate legal policy responses on a prefix tree without revealing private reports."""

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "continuation"
sys.path.insert(1, str(STUDY))
from collect import inventory, panels, sources
from scoring import FIELDS, INDEX, KEYS, NAMES, direct, readouts, require

METHODS = ("mixed", "mode", "mean", "greedy", "plan", "wide", "coin", "fresh")
OPPONENTS = ("original", "forecast", "reverse", "fitted", "oracle_reverse", "worst")
POSITIONS = tuple((1 << t) + c for t in range(4) for c in range(1 << t))
COIN = tuple(32 if not t else 64 * (r & 1) for t, x, c, r in KEYS)
FRESH = (32,) * 170


@dataclass
class Past:
    n: int = 0
    ones: int = 0
    guesses: int = 0
    correct: int = 0

    def observe(self, guess, hit, cues):
        """Recover a past bit from the guesser's own reward in a completed game."""
        require(
            guess in (0, 1) and hit in (0, 1) and 0 <= cues < 8,
            "completed observations",
        )
        x = guess if hit else 1 - guess
        self.n += 1
        self.guesses += guess
        self.ones += x
        self.correct += (cues if x else cues ^ 7).bit_count()

    def forecast(self):
        return self.ones + 1, self.n + 2, self.correct + 1, 3 * self.n + 2


def tables(fields, level, past):
    counts = past.n, past.guesses, past.correct
    require(list(map(int, fields[3:6])) == list(counts), "past games")
    start = 13 + 43 * level
    raw = tuple(FIELDS.iter_unpack(bytes.fromhex(fields[start])))
    votes, _ = readouts(raw, 8 << level, *direct(counts))
    result = {}
    for name in METHODS[:-2]:
        j = NAMES.index(name)
        result[name] = votes[j], float(fields[start + 1 + 3 * j])
    result["coin"] = COIN, 0.5
    result["fresh"] = FRESH, 29 / 64
    return result


def children(t, x, c, r):
    if t == 3:
        return ()
    return tuple(INDEX[t + 1, x, 2 * c + a, 2 * r] for a in (0, 1))


BRANCHES = tuple(
    (16 * x + (1 << t) + c, x, t, r & 1, children(t, x, c, r)) for t, x, c, r in KEYS
)


def private(votes):
    """Sum over hidden past reports separately for each X and public cue prefix."""
    require(
        len(votes) == 170 and all(0 <= v <= 64 for v in votes), "reporter probabilities"
    )
    reaches = [1, 1] + [0] * 168
    yes = [0] * 32
    base = [0] * 32
    for k, (slot, x, t, last, child) in enumerate(BRANCHES):
        if reaches[k]:
            y = votes[k] * reaches[k]
            z = (64 - votes[k]) * reaches[k]
            yes[slot] += y
            base[slot] += 2 * (y if x else z)
            if t:
                base[slot] -= z if last else y
            for zero in child:
                reaches[zero] = z
                reaches[zero + 1] = y
    return yes, base


@lru_cache(maxsize=512)
def factors(p, n, c, d):
    """Give all stages the common denominator n times d cubed times 64 to the fourth."""
    require(n > 0 and d > 0 and 0 <= p <= n and 0 <= c <= d, "probability range")
    weights = []
    for slot in POSITIONS:
        t = slot.bit_length() - 1
        ones = slot.bit_count() - 1
        gain = (d * 64) ** (3 - t)
        x0 = (n - p) * c ** (t - ones) * (d - c) ** ones * gain
        x1 = p * c**ones * (d - c) ** (t - ones) * gain
        total = (x0 + x1) * 64 ** (t + 1)
        weights.append((x0, x1, total, 2 * ones - t))
    return weights


def response(votes, forecast):
    yes, base = private(votes)
    action = []
    for i, (x, y, total, _) in zip(POSITIONS, factors(*forecast), strict=True):
        margin = total - 2 * (x * yes[i] + y * yes[16 + i])
        action.append((y - x, margin))
    return yes, base, action


def match(signal, zero, one):
    """Twice the matching mass, with a fresh fair guess on ties."""
    return 2 * one if signal > 0 else 2 * zero if signal < 0 else one + zero


def score(policy, p, q, cue):
    """Use the actual law only to score the frozen response and find the offline minimum."""
    require(0 <= q <= 100, "guess bias")
    yes, base, action = policy
    direct = original = fitted = worst = forecast = oracle_reverse = 0
    for i, (x, y, total, balance), (estimate, r) in zip(
        POSITIONS, factors(p, 100, cue, 100), action, strict=True
    ):
        direct += x * base[i] + y * base[16 + i]
        one = x * yes[i] + y * yes[16 + i]
        zero = total - one
        guess = q if balance == 0 else 100 * int(balance > 0)
        original += guess * one + (100 - guess) * zero
        forecast += match(estimate, zero, one)
        fitted += match(r, zero, one)
        oracle_reverse += match(x - y, zero, one)
        worst += min(one, zero)
    scale = 32 * 100**4 * 64**4
    reverse = scale // 4 - forecast
    require(
        2 * worst <= min(forecast, reverse, fitted, oracle_reverse)
        and 100 * worst <= original,
        "response bound",
    )
    return (
        (100 * direct + 6 * original) / (100 * scale),
        (direct + 3 * forecast) / scale,
        (direct + 3 * reverse) / scale,
        (direct + 3 * fitted) / scale,
        (direct + 3 * oracle_reverse) / scale,
        (direct + 6 * worst) / scale,
    )


def records(folder):
    sources()
    runs = panels()
    names = {f"{r[0]}.tsv.xz" for r in runs}
    items = list(folder.iterdir())
    require(
        len(items) == len(names) and {p.name for p in items} == names,
        "missing or extra records",
    )
    require(inventory("records.sha256", folder) == names, "record inventory")
    require(
        len(runs) == 4
        and [(tag, first % 2, n) for tag, first, n in runs[2:]]
        == [("a", 0, 384), ("b", 0, 384)],
        "panel order and balance",
    )
    return runs[2:]
