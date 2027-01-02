"""Reconstruct public histories and spot check paired rollouts on a scalar board."""

import math
import sys
from fractions import Fraction

from compile import HERE

sys.path.insert(0, str(HERE.parent / "alarm"))
from audit import MOD, alarms, captures, criterion, ratios, rim, words
from records import require

sys.path.pop(0)

MODES = (0, 2, 7, 3, 4, 5, 6, 8)
UNIFORM = (1, 0, 0, 0, 0, 0, 0, 0)
BORDER = (0, 1, 0, 0, 0, 0, 0, 0)
CHANGED = (0, 1, 1, 1, 1, 1, 1, 0)
PRIOR = (6, 1, 1, 1, 1, 1, 1, 0)


class Board:
    def __init__(self):
        self.stones = [{28, 35}, {27, 36}]
        self.player = 0
        self.last = None
        self.passes = 0

    def moves(self):
        left, right = self.stones
        own, other = self.stones[self.player], self.stones[1 - self.player]
        return sorted(
            a for a in set(range(64)) - left - right if captures(a, own, other)
        ) or [64]

    def support(self, legal, rule):
        own, other = self.stones[self.player], self.stones[1 - self.player]
        score = {
            a: criterion(a, 0, self.player, MODES[rule], own, other, self.last)
            for a in legal
        }
        best = max(score.values())
        return [a for a in legal if score[a] == best]

    def choose(self, legal, law, rng):
        coin, word = next(rng), next(rng)
        options = legal
        if law and len(legal) > 1 and (law != 6 or coin % 2 == 0):
            options = self.support(legal, law)
        return options[word % len(options)]

    def play(self, a):
        if a == 64:
            self.passes += 1
        else:
            own, other = self.stones[self.player], self.stones[1 - self.player]
            flips = captures(a, own, other)
            require(flips, "illegal placement")
            own.update(flips | {a})
            other.difference_update(flips)
            self.last = a
            self.passes = 0
        self.player = 1 - self.player

    def pair(self, moves, law, tape):
        payoff = []
        steps = 0
        for a in moves:
            b = Board()
            b.stones = [s.copy() for s in self.stones]
            b.player = self.player
            b.play(a)
            steps += 1
            rng = words(tape)
            while b.passes < 2:
                mode = 0 if b.player == self.player else law
                b.play(b.choose(b.moves(), mode, rng))
                steps += 1
            diff = len(b.stones[self.player]) - len(b.stones[1 - self.player])
            payoff.append((diff > 0) - (diff < 0))
        return (*payoff, steps)


def mass(actions, a):
    if a not in actions:
        return 0
    return (MOD - 1 - actions.index(a)) // len(actions) + 1


def forecast(likelihoods):
    def marginal(seq):
        return sum(math.prod(seq[s:]) for s in range(9)) / 9

    return [6, *(marginal(row) for row in likelihoods), 0]


def check_opening(job, path, observed, cue, alarm, forecasted, masks):
    _, scenario, seat, c, seed, *_ = job
    board = Board()
    rng = words(seed)
    seq = []
    flags = []
    likelihoods = [[] for _ in range(6)]
    for action in path:
        legal = board.moves()
        monitored = board.player == seat % 2
        past = 4 if scenario == 8 else scenario
        mode = past if monitored and len(seq) >= c % 9 else 0
        require(
            board.passes < 2 and action == board.choose(legal, mode, rng), "opening"
        )
        if monitored and len(legal) > 1:
            own, other = board.stones[board.player], board.stones[1 - board.player]
            seq.append(tuple(ratios(legal, own, other, board.last, action)))
            if 0 < sum(map(rim, legal)) < len(legal):
                flags.append(rim(action))
            for mode, series in enumerate(likelihoods, 1):
                factor = Fraction(
                    mass(board.support(legal, mode), action), mass(legal, action)
                )
                series.append((1 + factor) / 2 if mode == 6 else factor)
        board.play(action)
    require(board.passes == 2 or len(path) == 39 + seat % 2, "opening end")
    expected = [
        board.stones[board.player],
        board.stones[1 - board.player],
        set(board.moves()) - {64},
    ]
    require(tuple(sum(1 << x for x in s) for s in expected) == masks, "board")
    require(observed == len(seq) and list(alarms(seq))[9] == alarm, "alarm")
    require((flags[:2] == [True, True]) == cue, "cue")
    for q, w in zip(forecast(likelihoods), forecasted, strict=True):
        require(math.isclose(float(q), w, rel_tol=1e-13), "posterior")
    return board


def draw(distribution, word):
    # Match the worker on exact boundaries and when subtracting a tiny final mass rounds to zero.
    total = 0.0
    for weight in distribution:
        total += weight
    remaining = (word >> 11) / 2**53 * total
    chosen = 0
    for index, weight in enumerate(distribution):
        if weight > 0:
            chosen = index
            remaining -= weight
            if remaining < 0:
                break
    return chosen


def check_samples(board, job, pair, posterior, cue, alarm, half, samples, truth):
    _, scenario, *_, comparison, audit = job
    future = 0 if scenario == 8 else scenario
    predictions = (
        UNIFORM,
        CHANGED,
        PRIOR,
        BORDER if cue else UNIFORM,
        posterior,
        posterior if alarm else UNIFORM,
        [int(i == future) for i in range(8)],
        posterior if half else UNIFORM,
    )
    rng = words(comparison)
    word = next(rng)
    tape = next(rng)
    for distribution, sample in zip(predictions, samples, strict=True):
        label = draw(distribution, word)
        require(sample == (label, *board.pair(pair, label, tape)), "comparison sample")
    require(truth == board.pair(pair, future, next(words(audit))), "audit sample")
