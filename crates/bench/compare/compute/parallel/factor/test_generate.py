"""Check generated evidence without importing either policy evaluator."""

import unittest
from fractions import Fraction as F
from math import fsum
from pathlib import Path
from runpy import run_path

from generate import _points, allocated, empirical, enumerate_model, rollouts, text


def read(graph, rule):
    """Slow independent fold for small rows. Solve reverse KL by ordinary bisection."""
    states, actions, outcomes = (graph[k] for k in ("states", "actions", "outcomes"))
    values = [0.0] * len(states)
    for i in reversed(range(len(states))):
        v, mix, penalty, stop = states[i]
        start = states[i - 1][-1] if i else 0
        if start == stop:
            values[i] = v
            continue
        q, weights = [], []
        for j in range(start, stop):
            p, end = actions[j]
            row = outcomes[actions[j - 1][-1] if j else 0 : end]
            q.append(
                fsum(w * (r + d * values[n]) for w, r, d, n in row)
                / fsum(e[0] for e in row)
            )
            weights.append(p)
        p = [w / fsum(weights) for w in weights]
        if rule == "max":
            score = max(q)
        else:
            if rule == "reverse":
                low, high = max(q), max(q) + penalty
                for _ in range(80):
                    z = (low + high) / 2
                    if z in (low, high):
                        break
                    if (
                        fsum(w * penalty / (z - x) for w, x in zip(p, q, strict=True))
                        > 1
                    ):
                        low = z
                    else:
                        high = z
                p = [w * penalty / (high - x) for w, x in zip(p, q, strict=True)]
            score = fsum(w * x for w, x in zip(p, q, strict=True))
        values[i] = v * mix + (1 - mix) * score
    return values[0], tuple(q)


def predict(s):
    return ((1, 1), 0.0) if s < 2 else ((), 0.0)


def step(s, a):
    return s * a, 1.0, s + 1


def sample(actions):
    return rollouts(
        0,
        2,
        len(actions),
        predict=predict,
        step=step,
        draw=lambda lane, t: actions[lane][t] / 2,
    )


class Generate(unittest.TestCase):
    def test_chance_cycle_and_signed_scores(self):
        def forecast(s):
            return ((1, 0, 2), 4) if s == "X" else ((), 3)

        def outcomes(s, a):
            if a == 0:
                return ((1, 1, -1, "X"), (3, -1, 0, "T"))
            self.assertEqual(a, 2)
            return ((1, -2, 1, "T"),)

        e = enumerate_model("X", 2, predict=forecast, outcomes=outcomes)
        self.assertEqual(e.labels, ((0, 2), (0, 2), (), (), ()))
        self.assertEqual(e.graph["levels"], [0, 1, 3, 5])
        self.assertEqual(read(e.graph, "max"), (1, (-0.75, 1)))
        c = e.cost
        self.assertEqual(
            (c.predictions, c.terminals, c.expansions, c.transitions), (3, 2, 4, 6)
        )

    def test_two_views_of_one_tape(self):
        tape = sample([(0, 0), (1, 1)])
        paths, grouped = empirical(tape), empirical(tape, merge=True)
        full = enumerate_model(
            0, 2, predict=predict, outcomes=lambda s, a: [(1, *step(s, a))]
        )
        self.assertEqual(full.graph, grouped.graph)
        self.assertEqual(read(paths.graph, "max")[1], (0, 1))
        self.assertEqual(read(paths.graph, "prior")[1], (0, 1))
        self.assertEqual(read(grouped.graph, "max")[1], (1, 1))
        self.assertEqual(read(grouped.graph, "prior")[1], (0.5, 0.5))
        self.assertEqual(paths.labels, ((0, 1), (0,), (1,), (), ()))
        self.assertEqual(
            (tape.cost.queries, tape.cost.draws, tape.cost.transitions), (5, 4, 4)
        )
        self.assertEqual((paths.cost.tape_bytes, grouped.cost.tape_bytes), (288, 288))
        for e, size in ((full, 352), (grouped, 352), (paths, 416)):
            self.assertEqual(e.cost.packed_bytes, size)
            self.assertEqual(e.cost.label_bytes, 32)
            self.assertEqual(e.cost.text_bytes, len(text(e.graph).encode("ascii")))
        self.assertEqual(text(full.graph).splitlines()[:2], ["3 3 4 4", "0 1 2 3"])

    def test_frequencies_are_conditional(self):
        tape = sample([(0, 0), (0, 0), (0, 1), (1, 1)])
        paths, grouped = empirical(tape), empirical(tape, merge=True)
        self.assertEqual(read(paths.graph, "prior"), (2 / 3, (1 / 3, 1)))
        self.assertEqual([w for w, *_ in grouped.graph["outcomes"]], [3, 1, 2, 2])
        self.assertEqual([p for p, _ in grouped.graph["actions"]], [1, 1, 1, 1])

    def test_hidden_history_invalidates_a_join(self):
        # Each hidden bit gives the same apparent key and forecast. The observed two trajectories agree with both models.
        rewards = ((-0.0, -1.0), (0.0, 1.0))
        tape = sample([(0, 0), (1, 1)])
        for line in tape.paths:
            self.assertEqual(line[1][1], rewards[line[0][0]][line[1][0]])
        merged = read(empirical(tape, merge=True).graph, "max")[1]
        self.assertGreater(merged[0], max(rewards[0]))

    def test_conflicting_predictions(self):
        values = iter((0, 1, 2))
        tape = rollouts(
            0,
            1,
            2,
            predict=lambda _: ((1,), next(values)),
            step=lambda *_: (0, 1, 1),
            draw=lambda *_: 0,
        )
        self.assertEqual(read(empirical(tape).graph, "max")[1], (1.5,))
        with self.assertRaises(ValueError):
            empirical(tape, merge=True)

    def test_missing_coverage(self):
        # A legal action may be masked or simply receive no credits. Neither can be recovered by changing the readout.
        def forecast(s):
            return ((1023, 1, 0), 0) if s == 0 else ((), 0)

        def transition(s, a):
            return 10 * a, 0, 1

        full = enumerate_model(
            0, 1, predict=forecast, outcomes=lambda s, a: [(1, *transition(s, a))]
        )
        tree = allocated(
            0, 17, 1, predict=forecast, step=transition, offset=lambda _: 0.5
        )
        self.assertEqual(full.labels[0], (0, 1))
        self.assertEqual(read(full.graph, "max")[0], 10)
        self.assertEqual(tree.labels[0], (0,))
        self.assertEqual(read(tree.graph, "max")[0], 0)
        self.assertGreater(transition(0, 2)[0], read(full.graph, "max")[0])

    def test_empirical_outcome_counts(self):
        events = iter(((1, 0, 2), (1, 0, 2), (-2, -1, 2)))
        tape = rollouts(
            0,
            1,
            3,
            predict=lambda s: ((1,), 0) if not s else ((), 3),
            step=lambda *_: next(events),
            draw=lambda *_: 0,
        )
        graph = empirical(tape, merge=True).graph
        self.assertEqual(graph["outcomes"], [(2, 1, 0, 1), (1, -2, -1, 1)])
        self.assertEqual(read(graph, "prior"), (-1, (-1,)))
        with self.assertRaises(ValueError):
            empirical(tape, merge="no")

    def test_exact_assignment(self):
        assign = run_path(
            str(Path(__file__).resolve().parents[1] / "recursive/rmcts.py")
        )["assign"]
        for x in (0, F(1, 3), 0.5, F(2**64 - 1, 2**64)):
            for n in range(1, 10):
                prior = (0, 1, 0, 2, 1)
                observed = dict(_points(prior, n, x))
                expected = assign(prior, n, x)
                # Place every ticket separately. Intervals include the left endpoint.
                counts = [0] * len(prior)
                for k in range(n):
                    location = (F(x) + k) * sum(prior) / n
                    slot = next(
                        i for i in range(len(prior)) if sum(prior[: i + 1]) > location
                    )
                    counts[slot] += 1
                self.assertEqual(expected, tuple(counts))
                self.assertEqual(tuple(observed.get(i, 0) for i in range(5)), expected)
        self.assertEqual(tuple(_points((1, 1), 1, F(1, 2))), ((1, 1),))

    def test_allocated_matches_recursive(self):
        recursive = run_path(
            str(Path(__file__).resolve().parents[1] / "recursive/rmcts.py")
        )["recursive"]

        def player(path):
            return 1 if sum(path) % 2 == 0 else -1

        def forecast(path):
            p = () if len(path) == 3 or path == (3,) else (2, 0, 5, 1)
            return p, (sum(path) - 1) / 8

        def transition(s, a):
            child = s + (a,)
            return 0, player(s) * player(child), child

        def describe(s):
            prior, v = forecast(s)
            return player(s), None if prior else v, (0, 2, 3) if prior else ()

        def offset(path):
            return F((sum(path) + 3) % 11, 11)

        for n in (2, 7, 19, 64):
            for depth in (2, None):
                e = allocated(
                    (),
                    n,
                    0.25,
                    predict=forecast,
                    step=transition,
                    offset=offset,
                    max_depth=depth,
                )
                (target,), cost = recursive(
                    [()],
                    n,
                    0.25,
                    describe=describe,
                    step=lambda s, a: s + (a,),
                    infer=lambda batch: map(forecast, batch),
                    offset=lambda _, s: offset(s),
                    max_depth=depth,
                )
                value, q = read(e.graph, "reverse")
                self.assertAlmostEqual(value, target.value, places=13)
                self.assertEqual(
                    e.labels[0], tuple(i for i, k in enumerate(target.counts) if k)
                )
                for i, x in zip(e.labels[0], q, strict=True):
                    self.assertAlmostEqual(x, target.q[i], places=13)
                self.assertEqual(e.cost.predictions, cost.rows)
                self.assertEqual(e.cost.terminals, cost.terminal_nodes)
                self.assertEqual(e.cost.transitions, cost.edges)
                self.assertEqual(
                    e.cost.unused,
                    cost.unused + cost.terminal_credits - cost.terminal_nodes,
                )
                self.assertEqual(e.cost.queries + e.cost.unused, n)

    def test_terminal_and_cutoff(self):
        for root in (0, 2):
            e = allocated(
                root, 4, 1, predict=predict, step=step, offset=lambda _: 0, max_depth=0
            )
            self.assertEqual(e.labels, ((),))
            self.assertEqual(e.graph["states"], [(0.0, 1.0, 1.0, 0)])
            self.assertEqual(e.cost.unused, 3)
        tape = rollouts(0, 4, 2, predict=predict, step=step, draw=lambda *_: 0)
        self.assertEqual((tape.cost.unused, tape.cost.terminals), (4, 2))

    def test_bad_contracts(self):
        for w in ((0, 0), (-1, 1), (float("inf"), 1)):
            with self.assertRaises(ValueError):
                enumerate_model(0, 1, predict=lambda _, w=w: (w, 0), outcomes=None)
        for event in (
            (0, 0, 1, 1),
            (1, 0, 0, 1),
            (1, 0, -2, 1),
            (1, float("nan"), 1, 1),
        ):
            with self.assertRaises(ValueError):
                enumerate_model(
                    0, 1, predict=predict, outcomes=lambda *_, event=event: [event]
                )
        with self.assertRaises(ValueError):
            allocated(
                0, 2, 1, predict=predict, step=lambda *_: (0, 0, 1), offset=lambda _: 0
            )
        with self.assertRaises(ValueError):
            rollouts(
                0, 1, 1, predict=predict, step=lambda *_: (0, 0, 1), draw=lambda *_: 0
            )
        with self.assertRaises(ValueError):
            tuple(_points((1, 2), 2, 1))


if __name__ == "__main__":
    unittest.main()
