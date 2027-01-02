"""Exact examples and an end-to-end synthetic replay test."""

import json
import subprocess
import tempfile
import unittest
from decimal import localcontext
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import collect
import review
import summarize


def eliminate(rows, columns):
    matrix = [list(map(F, row)) for row in rows]
    rank = 0
    for i in range(columns):
        pivot = next((j for j in range(rank, len(matrix)) if matrix[j][i]), None)
        if pivot is None:
            continue
        matrix[pivot], matrix[rank] = matrix[rank], matrix[pivot]
        factor = matrix[rank][i]
        base = matrix[rank] = [x / factor for x in matrix[rank]]
        for j, row in enumerate(matrix):
            if j != rank and row[i]:
                matrix[j] = [x - row[i] * y for x, y in zip(row, base, strict=True)]
        rank += 1
    return rank, matrix


def features(a, actions, z):
    return tuple(x if i == a else 0 for i in range(actions) for x in z)


def rank_check(visible):
    # One deterministic legal cyclic mask, identical across all six strata.
    rows = []
    for t, s in product((-1, 0, 1), (-1, 1)):
        for index, x in enumerate((-1, F(-3, 4), F(-1, 2), F(1, 2), 1)):
            for k in range(visible):
                a = (index + k) % 3
                rows.append(features(a, 3, (1, x, s, t, x * s, x * t)))
    rank = eliminate(rows, 18)[0]
    assert rank == eliminate(rows * 2, 18)[0]
    return rank


def solve(rows, phi, policy, discount, penalty):
    n = len(phi(0, 0))
    matrix = [[penalty * int(i == j) for j in range(n)] + [0] for i in range(n)]
    grouped = [row[:] for row in matrix]
    cross = {}
    for t, a, reward, successor in rows:
        x = phi(t, a)
        y = phi(successor, policy[successor]) if successor is not None else [0] * n
        for i in range(n):
            matrix[i][n] += x[i] * reward
            grouped[i][n] += x[i] * reward
            for j in range(n):
                matrix[i][j] += x[i] * (x[j] - discount * y[j])
                grouped[i][j] += x[i] * x[j]
            if successor is not None:
                cross.setdefault(successor, [0] * n)[i] += discount * x[i]
    for successor, column in cross.items():
        y = phi(successor, policy[successor])
        for i in range(n):
            for j in range(n):
                grouped[i][j] -= column[i] * y[j]
    assert grouped == matrix
    rank, reduced = eliminate(matrix, n)
    if rank != n:
        return None
    return [row[n] for row in reduced]


def greedy(rows, shared, penalty):
    def phi(t, a):
        z = (1, t - 1) if shared else tuple(int(t == j) for j in range(3))
        return features(a, 2, z)

    policy = (0, 0, 0)
    for _ in range(8):
        w = solve(rows, phi, policy, F(1, 2), penalty)
        assert w is not None
        q = [
            [sum(x * y for x, y in zip(phi(t, a), w, strict=True)) for a in range(2)]
            for t in range(3)
        ]
        updated = tuple(int(v[1] > v[0]) for v in q)
        if updated == policy:
            return policy, q
        policy = updated
    raise AssertionError("unresolved policy")


def check():
    assert [rank_check(k) for k in (1, 2, 3)] == [15, 18, 18]
    rewards = [[0, F(1, 4)], [F(1, 4), 0], [0, F(1, 4)]]
    rows = [
        (t, a, rewards[t][a], t + 1 if t < 2 else None)
        for t, a in product(range(3), range(2))
    ]
    for penalty in [0, 1]:
        backward = []
        future = 0
        for reward in reversed(rewards):
            q = [(payoff + future / 2) / (1 + penalty) for payoff in map(F, reward)]
            future = max(q)
            backward.insert(0, q)
        policy, fitted = greedy(rows, False, penalty)
        assert policy == (1, 0, 1) and fitted == backward
    shared, _ = greedy(rows, True, 0)
    assert shared == (1, 1, 1)

    def score(p):
        return sum(F(rewards[t][a], 2**t) for t, a in enumerate(p))

    assert score(policy) == F(7, 16) and score(shared) == F(5, 16)

    # LSTDQ solves a projected fixed point. Squared one-step residuals differ.
    data = [(0, 0, 0, 0), (0, 0, 1, None)]
    lstd = solve(data, lambda t, a: [1], (0,), F(1, 2), 0)
    assert lstd == [F(2, 3)] and F(1, 1 + F(1, 2) ** 2) == F(4, 5)

    # Full column rank of X and positive diagonal shift can still give A=0.
    def phi(t, a):
        return [F(1, 4) if t == 0 else 1]

    assert solve([(0, 0, 1, 1)], phi, (0, 0), F(1, 2), F(1, 16)) is None


class Trial(unittest.TestCase):
    def test_rational_micro_examples(self):
        check()

    def test_sealed_gate(self):
        means = {"FQI": 0.1, "Local": 0.2, "Pooled": 0.15, "Quadratic": 0.2 + 1e-11}
        self.assertEqual(summarize.winner(means), "Local")
        means["FQI"] = None
        self.assertIsNone(summarize.winner(means))
        reports = [
            {
                "optimal": 0.25,
                "scores": {"Local": {"return": 0.0}, "LSPI": {"return": diff}},
            }
            for diff in (-0.025, 0.10)
        ]
        full = summarize.paired(reports, "Local")
        self.assertTrue(full[-2])
        self.assertFalse(full[-1])
        self.assertEqual(full[7], 1)
        reports[1]["scores"]["LSPI"] = None
        interrupted = summarize.paired(reports, "Local")
        self.assertEqual(interrupted[:3], (1, None, None))
        self.assertFalse(interrupted[-1])
        self.assertAlmostEqual(interrupted[8], 0.1125)

    def test_tiny_replay(self):
        # Fixed test vector, independent of the committed histories.
        root = "0" * 64
        histories = [collect.history(root, name, 0) for name in collect.TASKS]
        tape = b"".join(h[0] for h in histories)
        labels = [label for h in histories for label in h[1]]
        rebuilt = list(review.replay(root, tape, number=1))
        self.assertEqual([h[0] for h in rebuilt], labels)
        broken = bytearray(tape)
        broken[6] ^= 1
        with self.assertRaisesRegex(ValueError, "observation"):
            next(review.replay(root, broken, number=1))
        with self.assertRaisesRegex(ValueError, "trailing bytes"):
            list(review.replay(root, tape + b"x", number=1))
        with tempfile.TemporaryDirectory() as td:
            worker = Path(td) / "worker"
            subprocess.run(
                ["rustc", *collect.FLAGS, "worker.rs", "-o", worker],
                cwd=collect.HERE,
                check=True,
            )
            raw = subprocess.check_output([worker], input=tape)
        with localcontext() as ctx:
            ctx.prec = 44
            for line, (label, counts) in zip(raw.splitlines(), rebuilt, strict=True):
                row = json.loads(line)
                report = collect.score(label, row)
                review.check(label, counts, row, report)
        row["fits"]["FQI"]["weights"][1][0] += 0.1
        with self.assertRaisesRegex(ValueError, "coefficient mismatch"):
            review.check(label, counts, row, report)
        row["counts"][0][0][0] += 1
        with self.assertRaisesRegex(ValueError, "prefix counts"):
            review.check(label, counts, row, report)


if __name__ == "__main__":
    unittest.main()
