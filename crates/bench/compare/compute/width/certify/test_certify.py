"""Check tie handling, shared suffixes, and exact costs without any archive."""

import unittest
from itertools import combinations, permutations, product

from models import Jobs, Stations
from planner import Cut, Work, decide, frontier, hindsight, supported

PLANS = ("Value", "Ordinary", "Owner", "Rival", "Other")


def cuts(prefixes):
    rows = []
    masks = []
    for i, costs in enumerate(prefixes):
        amounts = sorted((c, a) for a, c in enumerate(costs))
        base = amounts[0][0]
        mask = sum(1 << a for c, a in amounts if c == base)
        rows.append(Cut((i,), amounts[0], amounts[1], 0, 1))
        masks.append((base, base + 1, mask))
    return rows, masks


class TestCertify(unittest.TestCase):
    def test_all_small_assignments_and_hindsight(self):
        possibilities = tuple(product((0, 1), repeat=3))
        for prefixes in product(possibilities, repeat=2):
            rows, masks = cuts(prefixes)
            worlds = {}
            common = 7
            for z in product((0, 1), repeat=2):
                scores = [
                    min(prefixes[h][a] + z[h] for h in range(2)) for a in range(3)
                ]
                best = min(scores)
                worlds[z] = scores.index(best)
                common &= sum(1 << a for a, c in enumerate(scores) if c == best)
            self.assertEqual(common, supported(masks))
            for z, action in worlds.items():
                shortest = min(
                    k
                    for k in range(3)
                    for known in combinations(range(2), k)
                    if all(
                        other == action
                        for alt, other in worlds.items()
                        if all(alt[i] == z[i] for i in known)
                    )
                )
                self.assertEqual(hindsight(rows, {(0,): z[0], (1,): z[1]}), shortest)
                for rule in PLANS:
                    work = Work()
                    answers = {(0,): z[0], (1,): z[1]}
                    self.assertEqual(decide(rows, rule, answers.pop, work), action)
                    self.assertGreaterEqual(work.calls, shortest)
                    self.assertEqual(work.calls, 2 - len(answers))

    def test_all_equal_and_complete_ties(self):
        rows, masks = cuts([(0, 0)] * 3)
        self.assertEqual(supported(masks), 3)
        for rule, count in zip(PLANS, [3, 3, 0, 3, 0], strict=True):
            work = Work()
            self.assertEqual(decide(rows, rule, lambda _: 1, work), 0)
            self.assertEqual(work.calls, count)
        self.assertEqual(supported([(0, 0, 1), (0, 0, 2)]), 3)
        # An exact competing suffix can win if all open costs reach their upper ends.
        self.assertEqual(supported([(0, 2, 1), (1, 1, 2)]), 0)
        self.assertEqual(supported([(0, 1, 1), (1, 1, 2)]), 1)

    def test_common_hidden_continuation_outside_the_box(self):
        # Costs v and v+1 share a downstream v. Separate intervals also allow the assignment (3,1).
        self.assertEqual(supported([(0, 3, 1), (1, 4, 2)]), 0)
        self.assertEqual(supported([(0, 3, 1)]), 1)
        for v in range(4):
            self.assertEqual(supported([(v, v, 1), (v + 1, v + 1, 2)]), 1)

    def test_upper_predictions_can_lose(self):
        rows = [Cut((0,), (0, 0), None, 0, 4), Cut((1,), (2, 1), None, 0, 0)]
        self.assertEqual(decide(rows, "Predict", self.fail, Work()), 1)
        for rule in PLANS:
            self.assertEqual(decide(rows, rule, lambda _: 1, Work()), 0)

    def test_jobs_against_permutations(self):
        jobs = ((3, 7, 4), (2, 2, 8), (1, 4, 7), (2, 6, 8), (3, 2, 3))
        costs = [[] for _ in jobs]
        for order in permutations(range(len(jobs))):
            t = score = 0
            for a in order:
                p, w, due = jobs[a]
                t += p
                score += w * max(0, t - due)
            costs[order[0]].append(score)
        q = list(map(min, costs))
        expected = min(q), q.index(min(q))
        self.assertEqual(Jobs(jobs).full(), q)
        self.assertEqual(Jobs(jobs).special(), expected)
        for rule, depth in product(PLANS, range(1, len(jobs))):
            model = Jobs(jobs)
            rows = frontier(model, depth, rule in ("Ordinary", "Rival"))
            action = decide(rows, rule, model.solve, model.work)
            self.assertEqual(action, expected[1])

    def test_stations_with_every_fare_tied(self):
        cases = [Stations((0,) * 256, 0) for _ in range(2)]
        q = cases[0].full()
        self.assertEqual(cases[1].special(), (min(q), q.index(min(q))))
        self.assertEqual(cases[0].work.steps, 32 + 32**2 + 6 * 32**3)


if __name__ == "__main__":
    unittest.main()
