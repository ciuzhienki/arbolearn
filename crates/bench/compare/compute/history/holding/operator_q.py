"""Exact one-step and repeat-until-exit action targets for a fixed finite kernel."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F

DISCOUNT = F(99, 100)


def require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Row:
    reward: F
    d: F
    other: tuple
    draws: int
    loops: int
    paid_loops: int

    def outside(self, v):
        return self.reward + sum((p * v[s] for s, p in self.other), F(0))

    def one(self, s, v):
        return self.outside(v) + self.d * v[s]

    def repeat(self, v):
        return self.outside(v) / (1 - self.d)


def row(s, events, gamma=DISCOUNT):
    require(0 <= gamma < 1 and isinstance(gamma, F), "exact discount")
    require(type(s) is int and s >= 0, "source ID")
    n = len(events)
    require(n > 0, "unobserved action")
    counts = Counter()
    total = F(0)
    paid = 0
    for state, r, end in events:
        require((type(r) is int or isinstance(r, F)) and isinstance(end, bool), "event")
        total += r
        if not end:
            require(type(state) is int and state >= 0, "exact live state")
            counts[state] += 1
            paid += int(s == state and r != 0)
    loops = counts.pop(s, 0)
    d = gamma * loops / n
    edges = tuple((i, gamma * m / n) for i, m in sorted(counts.items()))
    require(n * (1 - d) == n * (1 - gamma) + gamma * (n - loops), "normalization")
    require(sum(p for i, p in edges) / (1 - d) <= gamma, "contraction")
    return Row(total / n, d, edges, n, loops, paid)


def model(menus, gamma=DISCOUNT):
    result = []
    for s, (ids, events) in enumerate(menus):
        require(
            len(ids) == len(set(ids)) and tuple(ids) == tuple(range(len(ids))),
            "ambiguous action IDs",
        )
        require(set(events) == set(ids), "incomplete action log")
        result.append(tuple(row(s, events[a], gamma) for a in ids))
    for choices in result:
        for obs in choices:
            require(
                all(i < len(result) and result[i] for i, _ in obs.other),
                "ambiguous state",
            )
    return tuple(result)


def backup(s, menu, v, repeat):
    if not repeat:
        return tuple(item.one(s, v) for item in menu)
    scores = tuple(item.repeat(v) for item in menu)
    best = max(scores)
    for item, q in zip(menu, scores, strict=True):
        g = item.outside(v) + item.d * best
        require(
            best - g == (1 - item.d) * (best - q) and (g == best) == (q == best),
            "restored Q",
        )
    return scores


def normalized(mdp):
    def compress(item):
        k = 1 - item.d
        other = tuple((i, p / k) for i, p in item.other)
        return Row(item.reward / k, F(0), other, item.draws, 0, 0)

    return tuple(tuple(map(compress, menu)) for menu in mdp)


def sweep(mdp, v, mode, compressed=None):
    require(mode in ("D", "R", "forward", "reverse"), "solver")
    values = list(v)
    read = v if mode in ("D", "R") else values
    menus = [()] * len(values)
    order = range(len(values))
    for s in reversed(order) if mode == "reverse" else order:
        if mdp[s]:
            scores = backup(s, mdp[s], read, mode == "R")
            if compressed is not None:
                require(mode == "R", "incorrect normalization")
                direct = tuple(r.outside(read) for r in compressed[s])
                require(scores == direct, "precomputed ratios")
                scores = direct
            values[s] = max(scores)
            menus[s] = tuple(a for a, q in enumerate(scores) if q == values[s])
    return tuple(values), tuple(menus)


def priorities(menus, orders):
    # ranks[a] is the global priority assigned to action a. Smaller ranks win ties.
    if all(len(options) <= 1 for options in menus):
        single = tuple(actions[0] if actions else -1 for actions in menus)
        return (single,) * len(orders)
    return tuple(
        tuple(
            min(actions, key=ranks.__getitem__) if actions else -1 for actions in menus
        )
        for ranks in orders
    )


def solve(mdp, policy):
    # Form I - gamma P and r. A uniform policy starts exact policy iteration.
    n = len(mdp)
    if policy is not None:
        require(len(mdp) == len(policy), "incomplete policy")
        for a, menu in zip(policy, mdp, strict=True):
            require(0 <= a < len(menu) if menu else a == -1, "invalid policy action")
    system = []
    for s, menu in enumerate(mdp):
        eq = [F(i == s) for i in range(n)] + [F(0)]
        if menu:
            subset = menu if policy is None else [menu[policy[s]]]
            for item in subset:
                eq[-1] += item.reward / len(subset)
                eq[s] -= item.d / len(subset)
                for i, p in item.other:
                    eq[i] -= p / len(subset)
        system.append(eq)
    for k in range(n):
        pivot = system[k]
        require(pivot[k] > 0, "discounted pivot")
        for right in system[k + 1 :]:
            if right[k]:
                gain = right[k] / pivot[k]
                for i in range(k, n + 1):
                    right[i] -= gain * pivot[i]
    v = [F(0)] * n
    for s in reversed(range(n)):
        eq = system[s]
        v[s] = (eq[-1] - sum(eq[i] * v[i] for i in range(s + 1, n))) / eq[s]
    for s, menu in enumerate(mdp):
        if menu:
            scores = backup(s, menu, v, False)
            value = (
                scores[policy[s]] if policy is not None else sum(scores) / len(scores)
            )
            require(v[s] == value, "policy residual")
    return tuple(v)
