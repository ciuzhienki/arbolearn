"""Exact public-pair allocation and competing one-batch policies."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations
from math import comb

LABELS = tuple(range(7))
PAIRS = tuple(combinations(LABELS, 2))
A = ((0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6))
B = ((0, 1), (0, 2), (0, 4), (1, 3), (2, 5), (3, 6))
BUDGET = 3
OPTIONS = tuple(combinations_with_replacement(LABELS, BUDGET))
# Scale the regret by the denominators for rates, erasures, and pair mixtures.
FACTOR = 16 * 64 * 8 * 42


def best(options, score):
    values = [(score(o), o) for o in options]
    goal = min(s for s, _ in values)
    return [o for s, o in values if s == goal]


def equal(options):
    return {o: F(1, len(options)) for o in options}


def average(law, score):
    assert sum(law.values()) == 1
    return sum(p * score(o) for o, p in law.items())


@lru_cache(None)
def counts(choice):
    return tuple(choice.count(i) for i in LABELS)


def total(graph, choice, costs):
    n = counts(choice)
    return sum(costs[n[i] + n[j]] for i, j in graph)


def design_loss(graph, choice):
    # Multiply the integrated proxy by 60.
    return total(graph, choice, (30, 10, 5, 3))


def missed(graph, choice):
    return total(graph, choice, (1, 0, 0, 0))


def neighbours(choice):
    return sorted(
        {
            tuple(sorted((*choice[:i], *choice[i + 1 :], j)))
            for i, old in enumerate(choice)
            for j in LABELS
            if old != j
        }
    )


def improve(score, exchange):
    @lru_cache(None)
    def walk(choice):
        if len(choice) < BUDGET:
            options = [tuple(sorted((*choice, v))) for v in LABELS]
        elif exchange:
            options = neighbours(choice)
            if min(map(score, options)) >= score(choice):
                return equal([choice])
        else:
            return equal([choice])
        winners = best(options, score)
        result = defaultdict(F)
        for w in winners:
            for c, q in walk(w).items():
                result[c] += q / len(winners)
        return dict(result)

    return walk(())


def public(graph):
    """Compute the five designs using only the observed edges."""

    @lru_cache(None)
    def loss(choice):
        return design_loss(graph, choice)

    return {
        "Diverse": equal(tuple(combinations(LABELS, BUDGET))),
        "Cover": equal(best(OPTIONS, lambda c: missed(graph, c))),
        "Greedy": improve(loss, False),
        "Swap": improve(loss, True),
        "Exact": equal(best(OPTIONS, loss)),
    }


def relabel(graph, labels):
    return tuple(sorted(tuple(sorted((labels[i], labels[j]))) for i, j in graph))


@lru_cache(None)
def degree_population():
    return Counter(
        relabel(g, (0, *a, *b))
        for g in (A, B)
        for a in permutations((1, 2, 3))
        for b in permutations((4, 5, 6))
    )


@lru_cache(None)
def first_two():
    # Up to permutation the first two edges meet or are disjoint.
    # Both orbits have size 105. Their posterior masses can differ.
    categories = (((0, 1), (0, 2)), ((0, 1), (2, 3)))
    assert comb(7, 4) * 3 == 7 * comb(6, 2) == 105
    population = Counter(relabel(g, p) for g in (A, B) for p in permutations(LABELS))
    groups = []
    denominator = 0
    for t in categories:
        witnesses = {g: w for g, w in population.items() if set(t) <= set(g)}
        branches = defaultdict(dict)
        for g, weight in witnesses.items():
            for pair in combinations(sorted(set(g) - set(t)), 2):
                branches[t + pair][g] = weight
                denominator += weight
        groups.append((t, dict(branches)))
    assert denominator * 105 == 2 * 5040 * comb(6, 2) * comb(4, 2)
    return groups, denominator


class Scorer:
    """Integer cost for reveal r/4 and deployment shift beta/8."""

    def __init__(self, r, beta):
        self.cost = tuple(r * (4 - r) ** i * 4 ** (3 - i) for i in range(4))
        self.beta = beta
        self.common = {}

    def value(self, graph, choice):
        if choice not in self.common:
            self.common[choice] = 2 * self.beta * total(PAIRS, choice, self.cost)
        return (8 - self.beta) * 7 * total(graph, choice, self.cost) + self.common[
            choice
        ]

    def oracle(self, graph):
        @lru_cache(None)
        def score(choice):
            return self.value(graph, choice)

        return {
            "Greedy*": improve(score, False),
            "Swap*": improve(score, True),
            "Oracle": equal(best(OPTIONS, score)),
        }

    def degree(self):
        """Optimize after averaging all hidden assignments with the same degrees."""
        pop = degree_population()
        return F(
            min(sum(w * self.value(g, c) for g, w in pop.items()) for c in OPTIONS),
            sum(pop.values()) * FACTOR,
        )

    def sequential(self):
        """Make each commitment using only edges already observed."""
        groups, denominator = first_two()

        @lru_cache(None)
        def finish(g, a, b):
            return min(self.value(g, tuple(sorted((a, b, c)))) for c in LABELS)

        def cost_four(t4, worlds, a):
            return min(
                sum(w * finish(g, a, b) for g, w in worlds.items())
                for b in {v for edge in t4 for v in edge}
            )

        def cost_two(t2, branches):
            return min(
                sum(cost_four(t4, gs, a) for t4, gs in branches.items())
                for a in {v for edge in t2 for v in edge}
            )

        result = F(sum(cost_two(t, rest) for t, rest in groups), denominator * FACTOR)
        finish.cache_clear()
        return result


def risk(graph, scorer, proposal):
    return average(proposal, lambda c: F(scorer.value(graph, c), FACTOR))


def evaluate(r, beta):
    scorer = Scorer(r, beta)
    rows = {}
    for source, g in zip("AB", (A, B), strict=True):
        policy = public(g)
        for target, other in zip("AB", (A, B), strict=True):
            rules = policy | scorer.oracle(other)
            rows[source + target] = {
                name: risk(other, scorer, law) for name, law in rules.items()
            }
    mean = {name: (v + rows["BB"][name]) / 2 for name, v in rows["AA"].items()}
    mean |= {"Degree*": scorer.degree(), "Online*": scorer.sequential()}
    rows["Mean"] = mean
    return rows


if __name__ == "__main__":
    names = [
        "Diverse",
        "Cover",
        "Greedy",
        "Swap",
        "Exact",
        "Greedy*",
        "Swap*",
        "Oracle",
        "Degree*",
        "Online*",
    ]
    print("r4", "beta8", "case", *names, sep="\t")
    for r in (1, 2, 3):
        for b in (0, 1, 8):
            for label, row in evaluate(r, b).items():
                print(r, b, label, *(row.get(key, "-") for key in names), sep="\t")
