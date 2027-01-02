"""A two-ply minimax tie with a nonuniform limiting posterior."""

from math import isclose, sqrt

from rmcts import batched, recursive

LIMIT = (1 - sqrt(2) + sqrt(3)) / 2


def closed_form(k):
    """Solve the two binary objectives directly as quadratics."""
    penalty = 1 / sqrt(2 * k)
    loss = penalty / (1 + penalty + sqrt(1 + penalty**2))
    gap = loss * (2 * k) / (2 * k + 1)
    ratio = gap * sqrt(4 * k + 2)
    second = 1 - 1 / (1 + ratio + sqrt(1 + ratio**2))
    return gap, second


def check(k):
    # Action 0 draws. Action 1 offers the opponent a draw or a loss.
    tree = {
        (): (1, None, (0, 1)),
        (0,): (-1, 0, ()),
        (1,): (-1, None, (0, 1)),
        (1, 0): (1, 0, ()),
        (1, 1): (1, 1, ()),
    }
    gap, second = closed_form(k)
    n = 4 * k + 3
    for search in (recursive, batched):
        (root,), cost = search(
            [()],
            n,
            1,
            describe=tree.__getitem__,
            step=lambda s, a: s + (a,),
            infer=lambda states: [((1, 1), 0)] * len(states),
            offset=lambda lane, path: 0,
        )
        if not (
            root.counts == (2 * k + 1,) * 2
            and cost.rows == 2
            and cost.terminal_credits == n - 2
            and isclose(root.q[1], gap, rel_tol=2e-15)
            and isclose(root.policy[1], second, rel_tol=2e-15)
        ):
            raise AssertionError((k, root, cost))
    return gap, second


if __name__ == "__main__":
    print("k\tq_gap\tposterior_second")
    for k in (1, 16, 4096, 10**12):
        gap, p = check(k)
        print(f"{k}\t{gap:.9g}\t{p:.9f}")
    print(f"limit\t0\t{LIMIT:.9f}")
