"""Reconstruct every decision from the seed, observed labels, and payment rule."""

from collections import Counter, defaultdict
from itertools import combinations

from common import CASES, EVIDENCE, Draw, policies, require

END = "ACCDBCDE"
KEYS = tuple(range(8))


def signature(word):
    unique = list(dict.fromkeys(word))
    return "".join(str(unique.index(label)) for label in word)


def trees(start, length):
    """List source words in every target order by swapping complete subtrees."""
    if length == 1:
        yield (start,)
        return
    half = length // 2
    for left in trees(start, half):
        for right in trees(start + half, half):
            yield left + right
            yield right + left


def partitions():
    table = defaultdict(list)
    for g in trees(0, 8):
        word = "".join(END[j] for j in g)
        table[signature(word)].append(g)
        for count in (2, 3):
            for group in combinations("ABCDE", count):
                changed = "".join("-" if t in group else t for t in word)
                table[signature(changed)].append(g)
    return table


LOOKUP = partitions()


def graph(rng):
    # Observation labels disappear after taking equality classes.
    for n in range(12, 1, -1):
        rng(n)
    exchange = [rng(2) for _ in range(7)]
    layer = [0]
    for _ in range(3):
        layer = [2 * k + 1 + (b ^ exchange[k]) for k in layer for b in (0, 1)]
    return [i - 7 for i in layer]


def demo(rng, seed, idx, routes, paying):
    words = []
    for t in KEYS:
        if idx == 0:
            if rng(100) < (35 if seed % 2 else 90):
                plan = routes.index(paying[rng(2)])
            else:
                plan = rng(8)
        elif idx == 1:
            plan = next((w - 8 for w in words if w >= 8), t)
        else:
            plan = rng(8)
        fail = rng(100) < 15
        words.append(plan + (8 if not fail and routes[plan] in paying else 0))
    return words


def library(words):
    """A shared lane becomes a junction if two positive paths diverge there."""
    freq = Counter(words)
    starts = {w % 8 for w in words if w >= 8}
    route = {j for j in starts if freq[8 + j] >= 2 and freq[8 + j] > freq[j]}
    root = {j for j in route if sum(k // 4 == j // 4 for k in starts) == 1}
    code = "".join(f"{sum(2**j for j in s):02x}" for s in (root, route))
    return code, root, route


def digits(values):
    return "".join(format(t, "x") for t in values)


def history(seed):
    rng = Draw(seed)
    sources = [graph(rng) for _ in range(3)]
    target = graph(rng)
    pay = [0, 4, 7]
    new = pay.pop(rng(3))
    changed = pay.copy()
    changed[rng(2)] = new
    merged, seen = [], set()
    fits = ""
    fields = []
    for idx, route in enumerate(sources):
        paths = demo(rng, seed, idx, route, pay)
        layout = signature("".join(END[j] for j in route))
        fields.extend((layout, digits(paths)))
        (found,) = LOOKUP[layout]
        require(tuple(route) == found, "source correspondence")
        merged.extend(8 * (x // 8) + found[x % 8] for x in paths)
        code, _, partial = library(paths)
        seen.update(found[j] for j in partial)
        fits += code
    code, whole, all_routes = library(merged)
    hits = {x - 8 for x in merged if x >= 8}
    retained = [set(), seen, all_routes, whole, hits]
    fields.extend((digits(merged), fits + code, "".join(str(len(s)) for s in retained)))
    letters = list(dict.fromkeys(END))
    group = [letters.pop(rng(5)), letters.pop(rng(4)), letters.pop(rng(3))]
    masks = [frozenset(target.index(x) for x in rewards) for rewards in (pay, changed)]
    layouts = [
        signature(["?" if END[j] in group[:n] else END[j] for j in target])
        for n in (2, 3)
    ]
    return fields, retained, layouts, masks


def hypotheses(config, retained):
    results = []
    for omitted in {0, 4, 7} - retained:
        eligible = {0, 4, 7} - {omitted}
        results.extend(frozenset(g.index(i) for i in eligible) for g in LOOKUP[config])
    return results


def info(hypotheses, goal):
    groups = set(hypotheses)
    distinct = 0
    if len(groups) == 2:
        a, b = groups
        distinct = sum(2**i for i in a ^ b)
    return f"{len(hypotheses)}/{len(groups)}/{int(goal in groups)}/{distinct}"


def tallies(models):
    return [sum(j in pair for pair in models) for j in KEYS]


def best_probe(models):
    """In a sorted list, element k is the larger member of exactly k pairs."""
    answers = []
    for j in KEYS:
        total = 0
        for result in (False, True):
            branch = [pair for pair in models if (j in pair) == result]
            total += sum(k * c for k, c in enumerate(sorted(tallies(branch))))
        answers.append(total)
    return answers.index(max(answers))


def reconstruct(sets, method, goal):
    _, name, update, fraction = method
    rescue = False
    if update == "target":
        ask = 0
        scores = [2 * (ask in goal)] + [1] * 7
    else:
        prior = sets[name]
        scores = tallies(prior)
        if update == "before":
            ask = None
        else:
            if update == "value":
                ask = best_probe(prior)
            elif update == "zero":
                ask = 0
            else:
                distance = [abs(4 * n - len(prior) * fraction) for n in scores]
                ask = distance.index(min(distance))
            if update == "local":
                scores[ask] = int(ask in goal) * len(prior)
            else:
                posterior = [m for m in prior if (ask in m) == (ask in goal)]
                if not posterior:
                    rescue = True
                    posterior = [
                        m for m in sets["structure"] if (ask in m) == (ask in goal)
                    ]
                scores = tallies(posterior)
    # The pair of two paying routes always delivers. Only mixed pairs can vary.
    points = 2
    for j in goal:
        for other in set(KEYS) - goal:
            points += (scores[j] >= scores[other]) + (scores[j] > scores[other])
    best = {j for j in KEYS if scores[j] == max(scores)}
    ranks = digits(sorted(scores).index(v) for v in scores)
    label = "-" if ask is None else digits([ask + 8 * (ask in goal)])
    return ask, f"{label}{ranks}{points:02d}{len(best & goal)}{len(best)}{int(rescue)}"


def check(tag, first, n, lines, chosen):
    plans = tuple(policies(chosen))
    cases = CASES if tag in ("a", "b") else CASES[:1]
    for seed in range(first, first + n):
        data, retained, layouts, masks = history(seed)
        for i, case in enumerate(cases):
            row = next(lines, "")
            require(row.endswith("\n"), "missing record or newline")
            fields = row[:-1].split("\t")
            sensor, goal = layouts[i // 2], masks[i % 2]
            sets = {
                name: hypotheses(sensor, x)
                for name, x in zip(EVIDENCE, retained, strict=True)
            }
            answers, traces = zip(
                *(reconstruct(sets, m, goal) for m in plans), strict=True
            )
            expected = [
                str(seed),
                case,
                *data,
                sensor,
                f"{sum(1 << j for j in goal):02x}",
                str(len(LOOKUP[sensor])),
                ",".join(info(v, goal) for v in sets.values()),
                str(len(set(answers) - {None})),
                *traces,
            ]
            require(fields == expected, f"replay {tag} {seed} {case}")
            yield fields
    require(next(lines, None) is None, "extra records")
