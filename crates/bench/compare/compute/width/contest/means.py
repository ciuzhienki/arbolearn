"""Independent checks of the uniform continuation objective."""

from fractions import Fraction
from functools import cache
from itertools import combinations, product

from replay import UNIT, require


def hex_means(root):
    # Completing both players' remaining moves cannot break a connection.
    us, _ = root.masks
    scores = dict.fromkeys(root.v, 0)
    links = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1))
    for five in combinations(root.v, 5):
        mask = us | sum(1 << x for x in five)
        fringe = [x for x in range(5) if mask & (1 << x)]
        seen = set(fringe)
        while fringe:
            square = fringe.pop()
            r, c = divmod(square, 5)
            for dr, dc in links:
                y, x = r + dr, c + dc
                if 0 <= y < 5 and 0 <= x < 5:
                    dst = 5 * y + x
                    if dst not in seen and mask & (1 << dst):
                        seen.add(dst)
                        fringe.append(dst)
        result = 1 if any(x >= 20 for x in seen) else -1
        for square in five:
            scores[square] += result
    return {x: Fraction(y, 70) for x, y in scores.items()}


def othello_means(root):
    def children(ours, theirs):
        for square, cell in enumerate(ours):
            if cell or theirs[square]:
                continue
            captures = set()
            for dr, dc in product((-1, 0, 1), repeat=2):
                if dr == dc == 0:
                    continue
                r, c = divmod(square, 8)
                ray = []
                while 0 <= (r := r + dr) < 8 and 0 <= (c := c + dc) < 8:
                    dst = 8 * r + c
                    if theirs[dst]:
                        ray.append(dst)
                    else:
                        if ours[dst]:
                            captures.update(ray)
                        break
            if captures:
                our_new = list(ours)
                their_new = list(theirs)
                for x in captures | {square}:
                    our_new[x], their_new[x] = True, False
                yield square, tuple(their_new), tuple(our_new)

    @cache
    def evaluate(ours, theirs, passed):
        after = [-evaluate(a, b, False) for _, a, b in children(ours, theirs)]
        if after:
            return sum(after) / len(after)
        if passed:
            count = sum(ours) - sum(theirs)
            return Fraction((count > 0) - (count < 0))
        return -evaluate(theirs, ours, True)

    planes = [tuple(bool(m & (1 << n)) for n in range(64)) for m in root.masks]
    result = {x: -evaluate(a, b, False) for x, a, b in children(*planes)}
    evaluate.cache_clear()
    return result


def validate(roots):
    for r in roots:
        if r.task == "hex":
            values = hex_means(r)
        elif r.index == 0:
            values = othello_means(r)
        else:
            continue
        require({a: x * UNIT for a, x in values.items()} == r.mu, "continuation means")
