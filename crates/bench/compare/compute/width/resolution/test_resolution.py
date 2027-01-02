"""Exact examples for planning one or several leaf evaluations."""

import unittest
from fractions import Fraction as F
from functools import cache
from itertools import combinations, combinations_with_replacement, pairwise, product

from oracle import Gain, Oracle
from resolution import Edge, Graph, Margin, allocate, gain

H = F(1, 2)
Q = F(1, 4)


def external(*edges):
    return "chance", edges


def constant(value):
    return external(Edge(0, 0, value))


def shared():
    # The common continuation reaches an unresolved maximum. The minimum always takes the first branch.
    return Graph(
        3,
        (
            ("max", (Edge(0), Edge(0, -1))),
            ("min", (Edge(1, -1), Edge(0, 0, 2))),
            external(Edge(3, mass=H), Edge(4, -1, mass=H)),
            external(Edge(3, mass=H), Edge(2, H, mass=H)),
        ),
        ((5, 6),),
    )


def conflict(sign=-1):
    return Graph(
        3,
        (
            external(Edge(0, 1, H, H), Edge(1, 1, H, H)),
            external(Edge(0, sign, H, H), Edge(2, 1, H, H)),
            constant(0),
        ),
        ((3, 5), (4, 5)),
    )


def joint(graph):
    """One slot per action tuple. Each score is the average over roots."""
    mass = F(1, len(graph.roots))
    start = graph.leaves + len(graph.nodes)
    scores = tuple(
        external(*(Edge(i, mass=mass) for i in actions))
        for actions in product(*graph.roots)
    )
    merged = tuple(range(start, start + len(scores)))
    return Oracle(Graph(graph.leaves, graph.nodes + scores, (merged,)))


def pair():
    return Graph(
        3,
        (
            external(Edge(0, mass=H), Edge(1, -1, mass=H)),
            ("max", (Edge(3), Edge(3, -1))),
            ("min", (Edge(4, 1, -Q), Edge(0, 0, Q))),
            external(Edge(2, Q / 2)),
            constant(0),
        ),
        ((5, 7), (6, 7)),
    )


class TestDecision(unittest.TestCase):
    def test_shortest_certificates_even_with_hindsight(self):
        def certifies(paid, separate):
            ranges = [(paid[i],) if i in paid else (-1, 0, 1) for i in range(3)]
            # The two actions are affine in (absolute x, y, z). These points cover every corner.
            values = [
                (H * (abs(x) + y), H * abs(x) + Q * z) for x, y, z in product(*ranges)
            ]
            if separate:
                a, b = zip(*values, strict=True)
                return min(a) >= max(b) or min(b) >= max(a)
            low = min(a - b for a, b in values)
            high = max(a - b for a, b in values)
            return low >= 0 or high <= 0

        # Four equal-width strata for y. Check all subsets, even ones selected after seeing all answers.
        for x, y, z in product((-1, 0, 1), (-3 * Q, -Q, Q, 3 * Q), (-1, 0, 1)):
            for separate in (False, True):
                world = (x, y, z)
                shortest = next(
                    n
                    for n in range(4)
                    for subset in combinations(range(3), n)
                    if certifies({i: world[i] for i in subset}, separate)
                )
                order = (1, 0, 2) if separate else (1, 2)
                self.assertEqual(shortest, 1 + separate + (abs(y) < H))
                self.assertTrue(
                    certifies({i: world[i] for i in order[:shortest]}, separate)
                )

    def test_common_switch_cancels_before_the_order_is_set(self):
        graph = shared()
        margin = graph.margin(0)
        self.assertEqual(margin, Margin(0, (0, H, -Q)))
        self.assertEqual(margin.order(), [1, 2])
        oracle = Oracle(graph)
        self.assertEqual(oracle.gap, margin.gap)
        self.assertEqual(oracle.gain(0), Gain(0, 0, 0))
        self.assertEqual(oracle.gain(1), Gain(H, F(11, 16), 3 * Q))
        self.assertEqual(oracle.gain(2), Gain(Q, F(3, 8), H))
        for y in (-1, -H, H, 1):
            slot = int(y < 0)
            self.assertEqual(margin.decide({1: y}.__getitem__, 2), (slot, 0, 1))
            self.assertEqual(Oracle(graph, {1: y}).decisions, ((0, slot),))
            boxes, _ = graph.bounds({1: y})
            self.assertLess(boxes[5 + slot][0], boxes[6 - slot][1])
        self.assertEqual(margin.decide({1: 0, 2: 1}.__getitem__, 2), (1, 0, 2))
        self.assertEqual(margin.decide({}.__getitem__, 0), (0, 3 * Q, 0))

    def test_opposite_requirements_on_a_shared_answer(self):
        graph = conflict()
        for root in graph.roots:
            single = Oracle(graph._replace(roots=(root,)))
            self.assertEqual(single.gain(0), Gain(0, F(3, 8), H))
        oracle = Oracle(graph)
        self.assertEqual(oracle.gain(0), Gain(H, 3 * Q, 1))
        self.assertIn((0, 0), oracle.response(0))
        with self.assertRaises(ValueError):
            allocate([graph.margin(0), graph.margin(1)], 1)
        names = list(graph.nodes)
        names[1] = external(Edge(3, -1, H, H), Edge(2, 1, H, H))
        private = Graph(4, tuple(names), ((4, 6), (5, 6)))
        self.assertEqual(Oracle(private).gain(0), Gain(0, F(3, 8), H))
        self.assertEqual(Oracle(conflict(1)).gain(0), Gain(0, 3 * Q, 1))

    def test_joint_loss_changes_the_query(self):
        local = Oracle(conflict())
        merged = joint(conflict())
        self.assertEqual(local.gap, 1)
        self.assertEqual(2 * merged.gap, H)
        self.assertEqual(merged.decisions, ((Q, 0),))
        for t, r in merged.response(0):
            self.assertEqual(2 * r, H * abs(t))
        actual = Gain(*(2 * x for x in merged.gain(0)))
        self.assertEqual(actual, Gain(0, Q, H))
        # An independent decision with a sure reduction of 3/8 beats both joint criteria.
        for a, b in zip(local.gain(0)[:2], actual[:2], strict=True):
            self.assertGreater(a, F(3, 8))
            self.assertLess(b, F(3, 8))

    def test_joint_commitment_can_change_the_actions(self):
        graph = Graph(
            1,
            (external(Edge(0, 1, Q / 2)), external(Edge(0, 1, Q)), constant(0)),
            ((1, 3), (2, 3)),
        )
        separate, merged = Oracle(graph), joint(graph)
        self.assertEqual(separate.decisions, ((F(7, 8), 0), (3 * Q, 0)))
        self.assertEqual(separate.gap, F(13, 8))
        # Product slot two means choosing the second and first actions respectively.
        self.assertEqual(merged.decisions, ((F(9, 16), 2),))

    def test_sweep_prices_a_shared_query(self):
        for graph in (shared(), conflict()):
            for paid in ({}, {1: F(1, 3)}, {2: -1}):
                margins = [graph.margin(j, paid) for j in range(len(graph.roots))]
                oracle = Oracle(graph, paid)
                for i in oracle.free:
                    self.assertEqual(gain(margins, i), oracle.gain(i))
        margins = [Margin(H, (x, H, 0, 0)) for x in (H, -H)]
        margins.append(Margin(0, (0, 0, 0, F(5, 8))))
        self.assertEqual(gain(margins, 0), (H, 3 * Q, 1))
        self.assertEqual(gain(margins, 3), (F(5, 8),) * 3)

    def test_one_leaf_left_and_an_interior_loss(self):
        graph = Graph(1, (("max", (Edge(0), Edge(0, -1))), constant(H)), ((1, 2), (0,)))
        self.assertIsNone(graph.margin(0))
        oracle = Oracle(graph)
        self.assertEqual(oracle.gap, H)
        self.assertEqual(oracle.gain(0), Gain(H, H, H))
        for x in (-1, 0, 1):
            known = Oracle(graph, {0: x})
            self.assertEqual(known.decisions, ((0, int(x == 0)), (0, 0)))
            self.assertEqual(known.gap, 0)

    def test_affine_endpoints_overstate_the_guarantee(self):
        graph = Graph(
            2, (external(Edge(0, mass=H), Edge(1, mass=H)), constant(0)), ((2, 3),)
        )
        oracle = Oracle(graph)
        self.assertEqual(oracle.gain(0), Gain(H, 3 * Q, 1))
        for x in (-1, 0, 1):
            self.assertEqual(Oracle(graph, {0: x}).gap, H * (1 - abs(x)))

    def test_distinct_laws_reverse_the_expected_gain(self):
        graph = Graph(
            2,
            (external(Edge(0, mass=F(3, 5)), Edge(1, mass=F(2, 5))), constant(0)),
            ((2, 3),),
        )
        oracle = Oracle(graph)
        first, second = (oracle.gain(i).uniform for i in (0, 1))
        self.assertGreater(first, second)
        # Keep one quarter of each uniform law. Put the rest at zero or equal endpoints.
        zero = oracle.gap - Oracle(graph, {0: 0}).gap
        ends = oracle.gap - H * sum(Oracle(graph, {1: x}).gap for x in (-1, 1))
        self.assertEqual(Q * first + 3 * Q * zero, F(2, 3))
        self.assertEqual(Q * second + 3 * Q * ends, 3 * Q)

    def test_identical_laws_before_orientation_are_insufficient(self):
        graph = Graph(
            2,
            (
                external(Edge(0, -1, F(2, 5), F(3, 5)), Edge(1, 1, F(2, 5), F(2, 5))),
                constant(0),
            ),
            ((2, 3),),
        )
        oracle = Oracle(graph)
        self.assertEqual(graph.margin(0).order(), [0, 1])

        def average(i, atom):
            at_point = oracle.gap - Oracle(graph, {i: atom}).gap
            return 3 * Q * at_point + Q * oracle.gain(i).uniform

        # The original variables have the same law putting extra mass at +1.
        self.assertEqual(average(0, 1), F(101, 240))
        self.assertEqual(average(1, 1), F(87, 160))
        self.assertLess(average(0, 1), average(1, 1))
        # Reflect the first law to make the oriented laws identical.
        self.assertGreater(average(0, -1), average(1, 1))

    def test_limit_with_switches(self):
        for graph in (shared(), conflict(), pair()):
            oracle = Oracle(graph)
            for i in oracle.free:
                gain = oracle.gain(i)
                self.assertTrue(
                    0
                    <= gain.guaranteed
                    <= gain.uniform
                    <= gain.possible
                    <= min(oracle.gap, graph.limit(i))
                )
        self.assertEqual(shared().limit(2), H)
        self.assertGreater(pair().limit(0), 0)
        self.assertEqual(pair().limit(0, {0: H}), 0)
        graph = Graph(2, (("max", (Edge(0), Edge(1))), constant(0)), ((2, 3),))
        self.assertGreater(graph.limit(1), 0)
        self.assertEqual(graph.limit(1, {0: 1}), 0)

    def test_a_correlation_constraint_invalidates_the_limit(self):
        # Action one reads only y. A separate x cannot matter on the box.
        graph = Graph(2, (constant(0),), ((1, 2),))
        self.assertEqual(graph.limit(0), 0)
        self.assertEqual(Oracle(graph).gain(0), Gain(0, 0, 0))
        # If x and y are known to be the same leaf, asking x resolves y as well.
        linked = Graph(1, (constant(0),), ((0, 1),))
        self.assertEqual(Oracle(linked).gain(0), Gain(1, 1, 1))

    def test_every_one_step_rule_prefers_the_small_reward(self):
        graph = pair()
        self.assertIsNone(graph.margin(0))
        oracle = Oracle(graph)
        self.assertEqual(oracle.gap, F(3, 8))
        for i in (0, 1):
            self.assertEqual(oracle.gain(i), Gain(0, 0, 0))
        self.assertEqual(oracle.gain(2), Gain(Q / 2, Q / 2, Q / 2))
        for x, y in product((-1, 0, 1), repeat=2):
            self.assertEqual(Oracle(graph, {0: x, 2: y}).gap, Q)
            self.assertEqual(Oracle(graph, {0: x, 1: y}).gap, Q / 2)

    def test_restricting_the_graph_reproduces_projected_sections(self):
        graph = pair()._replace(roots=((3, 4, 5, 6), (0, 1, 7)))
        oracle = Oracle(graph)
        points = oracle.response(0)
        self.assertGreater(len(points), 2)
        for (x, u), (y, v) in pairwise(points):
            self.assertEqual(Oracle(graph, {0: x}).gap, u)
            self.assertEqual(Oracle(graph, {0: (x + y) / 2}).gap, (u + v) / 2)

    def test_disjoint_budget_and_zero_cost_stop(self):
        first = Margin(H, (H, H, 0))
        other = Margin(0, (0, 0, Q / 2))
        self.assertEqual(allocate((first, other), 1), (Q / 2, (0, 1)))
        self.assertEqual(allocate((first, other), 2), (H, (2, 0)))
        self.assertEqual(allocate((first,), 1), (0, (0,)))
        self.assertEqual(gain((first,), 0), (0, F(3, 8), H))
        self.assertEqual(allocate((first, other), 8), (F(5, 8), (2, 1)))
        solved = Margin(1, (H, H))
        self.assertEqual(solved.decide({}.__getitem__, 2), (0, 0, 0))
        self.assertEqual(allocate((solved,), 2), (0, (0,)))

    def test_disjoint_guarantees_against_adaptive_interleaving(self):
        @cache
        def worst(centers, remaining, k):
            if not k:
                return sum(
                    max(0, sum(a for j, a in remaining if j == i) - abs(d))
                    for i, d in enumerate(centers)
                )
            choices = []
            for slot, (i, a) in enumerate(remaining):
                rest = remaining[:slot] + remaining[slot + 1 :]
                # All centers and magnitudes are integers, so this grid includes cancellation.
                choices.append(
                    max(
                        worst(centers[:i] + (d,) + centers[i + 1 :], rest, k - 1)
                        for d in range(centers[i] - a, centers[i] + a + 1)
                    )
                )
            return min(choices)

        available = ((0, 1), (0, 2), (1, 2), (1, 1))
        for centers in product((-1, 0, 2), repeat=2):
            margins = (
                Margin(centers[0], (1, -2, 0, 0)),
                Margin(centers[1], (0, 0, 2, 1)),
            )
            for k in range(5):
                improvement = allocate(margins, k)[0]
                self.assertEqual(
                    improvement,
                    worst(centers, available, 0) - worst(centers, available, k),
                )

    def test_adaptive_split_can_improve_the_mean(self):
        # First ask x for (x+y)/2. The other root has difference z/4.
        first = Margin(0, (H, H, 0))
        other = Margin(0, (0, 0, Q))
        self.assertEqual(allocate((first, other), 2), (1, (2, 0)))
        self.assertEqual(first.gap - gain((first,), 0)[1], other.gap)
        # The second query clears either remaining gap. Integrate the smaller one.
        knots = (-1, -H, 0, H, 1)
        values = [min(other.gap, Margin(H * x, (H,)).gap) for x in knots]
        self.assertEqual(max(values), other.gap)
        self.assertEqual(sum((a + b) / 8 for a, b in pairwise(values)), F(3, 16))

    def test_budget_theorem_against_adaptive_choices(self):
        @cache
        def best(d, slopes, k, law, sorted_only):
            if k == 0:
                loss = max(0, sum(slopes) - abs(d))
                return loss if law != "open" else int(loss != 0)
            values = []
            for i, a in enumerate(slopes):
                # Integer contributions include a worst reply that moves the center toward zero.
                effects = range(-a, a + 1) if law == "worst" else (-a, 0, a)
                tail = slopes[:i] + slopes[i + 1 :]
                scores = [best(d + t, tail, k - 1, law, sorted_only) for t in effects]
                values.append(max(scores) if law == "worst" else sum(scores, F()) / 3)
                if sorted_only:
                    break
            return min(values)

        for coeff in combinations_with_replacement((1, 2, 3), 3):
            slopes = tuple(reversed(coeff))
            for d in range(sum(slopes) + 1):
                m = Margin(d, slopes)
                for k, improvement in enumerate(m.guarantees()):
                    self.assertEqual(
                        best(d, slopes, k, "worst", False), m.gap - improvement
                    )
                    for law in ("mean", "open"):
                        self.assertEqual(
                            best(d, slopes, k, law, False),
                            best(d, slopes, k, law, True),
                        )

    def test_reject_unsound_inputs(self):
        for graph in (
            Graph(1, (external(Edge(1)),), ((0,),)),
            Graph(1, (external(Edge(0, mass=H)),), ((0,),)),
            Graph(1, (external(Edge(0, 2)),), ((0,),)),
            Graph(1, (("min", (Edge(0, mass=H),)),), ((0,),)),
        ):
            with self.assertRaises(ValueError):
                Oracle(graph)
        for paid in ({1: 0.0}, {1: 2}, {-1: 0}):
            with self.assertRaises(ValueError):
                Oracle(shared(), paid)
        unresolved = pair().margin(0)
        for margins in ([unresolved], [shared().margin(0), Margin(0, (H,))]):
            with self.assertRaises(ValueError):
                gain(margins, 0)
            with self.assertRaises(ValueError):
                allocate(margins, 1)


if __name__ == "__main__":
    unittest.main()
