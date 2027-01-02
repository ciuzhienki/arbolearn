"""Independent checks by replaying qualities, missing observations, and decisions."""

import hashlib
import unittest
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from pathlib import Path

from design import FACTOR, A, B, Scorer, evaluate, public

D = 7
ALL = tuple(combinations(range(D), 2))
BATCHES = tuple(combinations_with_replacement(range(D), 3))


def losses(r, c):
    # Twice the number of mistakes. One means uniformly breaking a tie.
    bad = Counter()
    for bits in product((0, 1), repeat=D):
        for flags in product((0, 1), repeat=3):
            opened = {x for x, on in zip(c, flags, strict=True) if on}
            w = r ** sum(flags) * (4 - r) ** (3 - sum(flags))
            posterior = [2 * bit if i in opened else 1 for i, bit in enumerate(bits)]
            for i, j in ALL:
                if bits[i] == bits[j]:
                    continue
                good, poor = (i, j) if bits[i] else (j, i)
                k = posterior[poor] - posterior[good]
                bad[i, j] += w * ((k >= 0) + (k > 0))
    # Fresh deployment mean gap is r/4 when the qualities differ.
    return {edge: F(r * bad[edge], 4 * (1 << D) * 64 * 2) for edge in ALL}


def check_formula():
    for r in (1, 2, 3):
        for chosen in ((0, 0, 0), (0, 0, 1), (0, 1, 2)):
            exact = losses(r, chosen)
            for (i, j), actual in exact.items():
                k = chosen.count(i) + chosen.count(j)
                assert actual == F(r, 16) * F(4 - r, 4) ** k
            for g in (A, B):
                for beta in (0, 1, 8):
                    avg = sum(exact[e] for e in g) / 6
                    all_pairs = sum(exact.values()) / 21
                    exact_mix = ((8 - beta) * avg + beta * all_pairs) / 8
                    assert exact_mix == F(Scorer(r, beta).value(g, chosen), FACTOR)


def exposure(c, graph):
    # No individual reveal probability appears in the public design.
    return [sum(skill in edge for skill in c) for edge in graph]


def check_triangle_and_optima():
    triangle = ((0, 1), (0, 2), (1, 2))
    for graph, target in [(A, (1, 2, 3)), (B, (0, 2, 3)), (triangle, (0, 1, 2))]:
        choices = combinations_with_replacement(range(3 if graph == triangle else 7), 3)
        values = [
            (sum(F(1, (s + 1) * (s + 2)) for s in exposure(c, graph)), c)
            for c in choices
        ]
        values.sort()
        assert values[0][0] < values[1][0] and values[0][1] == target
        if graph != triangle:
            rules = public(graph)
            assert rules["Exact"] == rules["Swap"] == {target: F(1)}


def independent_oracles():
    # Primary case. The integer scale is shared by every assignment.
    @lru_cache(None)
    def weight(c, graph):
        return 49 * sum(4 ** (3 - s) for s in exposure(c, graph)) + 2 * sum(
            4 ** (3 - s) for s in exposure(c, ALL)
        )

    # Assignments within each degree are exchangeable.
    by_profile = defaultdict(list)
    for c in BATCHES:
        sig = (
            c.count(0),
            *(
                tuple(sorted(c.count(i) for i in group))
                for group in ((1, 2, 3), (4, 5, 6))
            ),
        )
        by_profile[sig].extend([weight(c, A), weight(c, B)])
    degree = min(F(sum(costs), len(costs)) for costs in by_profile.values())
    assert 3 * degree / FACTOR == Scorer(3, 1).degree()

    # Select physical edges first, then assign all compatible labels.
    stages = defaultdict(lambda: defaultdict(Counter))
    for g in (A, B):
        for obs in combinations(g, 2):
            nodes = sorted({v for pair in obs for v in pair})
            rem = sorted(set(range(D)) - set(nodes))
            tag = ((0, 1), (0, 2) if len(nodes) == 3 else (2, 3))
            for order in permutations(range(len(nodes))):
                mapping = dict(zip(nodes, order, strict=True))
                if sorted(tuple(sorted(mapping[x] for x in e)) for e in obs) != list(
                    tag
                ):
                    continue
                for other in permutations(range(len(nodes), D)):
                    mapping.update(zip(rem, other, strict=True))
                    edges = tuple(
                        sorted(tuple(sorted(mapping[x] for x in e)) for e in g)
                    )
                    for more in combinations(
                        [edge for edge in edges if edge not in tag], 2
                    ):
                        stages[tag][more][edges] += 1
    mass = 0
    total = 0
    for init, groups in stages.items():
        first_actions = set(init[0] + init[1])
        costs = Counter()
        for later, worlds in groups.items():
            mass += sum(worlds.values())
            second_actions = first_actions | set(later[0] + later[1])
            matrix = Counter()
            for graph, m in worlds.items():
                # Drop each probe in turn to find the best completions.
                optimum = {}
                for c in BATCHES:
                    score = weight(c, graph)
                    for i in range(3):
                        pair = c[:i] + c[i + 1 :]
                        optimum[pair] = min(optimum.get(pair, score), score)
                for a, b in product(first_actions, second_actions):
                    matrix[a, b] += m * optimum[tuple(sorted((a, b)))]
            for a in first_actions:
                costs[a] += min(matrix[a, b] for b in second_actions)
        total += min(costs.values())
    online = F(3 * total, mass * FACTOR)
    assert mass == 8640 and online == Scorer(3, 1).sequential()


class TestDesign(unittest.TestCase):
    def test_original_protocol(self):
        # Recover the private text before the three copy edits.
        text = Path(__file__).with_name("protocol.md").read_text(encoding="utf-8")
        original = (
            text.replace("choosing in advance", "preselecting")
            .replace("edge (i,j)", "edge ij")
            .replace("among the best available choices", "among available maximizers")
        )
        self.assertEqual(
            hashlib.sha256(original.encode()).hexdigest(),
            "01aa7ee408b2c29a9520b8396bc342bde3b6de962012e181d55050f5867cab03",
        )

    def test_replay(self):
        check_formula()

    def test_control(self):
        check_triangle_and_optima()

    def test_information_limits(self):
        independent_oracles()

    def test_primary(self):
        rows = evaluate(3, 1)
        self.assertEqual(rows["Mean"]["Exact"], F(399, 8192))
        self.assertEqual(rows["Mean"]["Degree*"], F(483, 8192))
        self.assertEqual(rows["Mean"]["Online*"], F(18683, 327680))
        self.assertEqual(rows["AB"]["Exact"], F(273, 4096))
        self.assertGreater(rows["AB"]["Exact"], rows["AB"]["Greedy"])
        self.assertEqual(rows["BA"]["Exact"], rows["BA"]["Greedy"])

        # Later diagnostic. Exchange the two trees without changing their weights.
        swapped = {k: (v + rows["BA"][k]) / 2 for k, v in rows["AB"].items()}
        self.assertEqual(swapped["Exact"], F(525, 8192))
        self.assertEqual(swapped["Greedy"], rows["Mean"]["Degree*"])
        self.assertEqual(swapped["Cover"], F(1071, 16384))
        self.assertEqual(
            (rows["Mean"]["Exact"] + 2 * swapped["Exact"]) / 3, rows["Mean"]["Degree*"]
        )

    def test_correlated_qualities_after_the_primary_check(self):
        # In A only the center differs from all the others.
        def loss(choice):
            risk = F(0)
            for edge in ALL:
                if 0 in edge:
                    weight = F(7, 48) * (edge in A) + F(1, 168)
                    attempts = sum(v in edge for v in choice)
                    risk += weight * F(3, 8) * F(1, 4) ** attempts
            return risk

        rules = public(A)
        self.assertEqual({loss(c) for c in rules["Exact"]}, {F(177, 3584)})
        self.assertEqual({loss(c) for c in rules["Greedy"]}, {F(165, 7168)})

    def test_coverage_tie_break_after_the_primary_check(self):
        for g in (A, B):
            ranking = {}
            for choice in BATCHES:
                hits = exposure(choice, g)
                ranking[choice] = (hits.count(0), -sum(hits))
            winners = [c for c in BATCHES if ranking[c] == min(ranking.values())]
            self.assertEqual(len(winners), 1)
            self.assertEqual(public(g)["Exact"], {winners[0]: F(1)})


if __name__ == "__main__":
    unittest.main()
