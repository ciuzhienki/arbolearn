"""Construct synthetic graphs before any rule sees the available evidence."""

from fractions import Fraction
from sys import float_info

import generate as g


def binary_section():
    def predict(key):
        if key in ((), (1,)):
            return (1, 1), 0
        return (), {(0,): 1, (1, 0): -3, (1, 1): 2}[key]

    def step(key, a):
        return 0, 1, (*key, a)

    yield (
        "credits",
        g.allocated((), 1003, 1, predict=predict, step=step, offset=lambda _: 0),
    )
    yield (
        "complete",
        g.enumerate_model(
            (), 2, predict=predict, outcomes=lambda k, a: [(1, *step(k, a))]
        ),
    )


def pooling():
    def predict(s):
        return ((1, 1) if s < 2 else ()), 0

    def step(s, a):
        return s * a, 1, s + 1

    tape = g.rollouts(
        0, 2, 2, predict=predict, step=step, draw=lambda lane, _: lane / 2
    )
    yield "paths", g.empirical(tape)
    yield "pooled", g.empirical(tape, merge=True)
    yield (
        "exact",
        g.enumerate_model(
            0, 2, predict=predict, outcomes=lambda s, a: [(1, *step(s, a))]
        ),
    )
    # Both laws produce the same recorded outcomes. Their predictions alone cannot certify pooling.
    yield (
        "memory",
        g.enumerate_model(
            (),
            2,
            predict=lambda key: predict(len(key)),
            outcomes=lambda key, a: [(1, key[0] * a if key else 0, 1, (*key, a))],
        ),
    )


def signed():
    def predict(key):
        d, k = key
        return ((1 + k, 2, 3) if d < 4 else ()), (k - d) / 8

    def next_step(key, action, ticket):
        d, k = key
        return (
            (action - k + ticket) / 8,
            (-1 if k == 1 else 0.875),
            (d + 1, (k + 2 * action + ticket) % 3),
        )

    yield (
        "chance",
        g.enumerate_model(
            (0, 0),
            4,
            predict=predict,
            outcomes=lambda k, a: [(2 - i, *next_step(k, a, i)) for i in range(2)],
            penalty=0.375,
        ),
    )
    yield (
        "allocated",
        g.allocated(
            (0, 0),
            97,
            1.5,
            predict=predict,
            step=lambda k, a: next_step(k, a, 0),
            offset=lambda path: Fraction((sum(path) * 7 + len(path)) % 13, 13),
        ),
    )
    # A deterministic tape of varying outcome indices. No frequency claim.
    tickets = iter((i * i + i // 3) % 2 for i in range(4 * 19))
    tape = g.rollouts(
        (0, 0),
        4,
        19,
        predict=predict,
        step=lambda k, a: next_step(k, a, next(tickets)),
        draw=lambda lane, d: Fraction((lane * 5 + d * 7) % 19, 19),
    )
    yield "lanes", g.empirical(tape)
    yield "joined", g.empirical(tape, merge=True)


def menu(q, p, t=1):
    return g.enumerate_model(
        0,
        1,
        predict=lambda s: (p if s == 0 else (), 0),
        outcomes=lambda _, a: [(1, q[a], 0, 1)],
        penalty=t,
    )


def cases():
    yield from binary_section()
    yield from pooling()
    yield from signed()
    yield "leaf", g.enumerate_model(0, 0, predict=lambda _: ((), -1), outcomes=None)
    yield (
        "chain",
        g.enumerate_model(
            0,
            64,
            predict=lambda d: ((1,) if d < 64 else (), 0.75),
            outcomes=lambda d, _: [(1, d / 1024, -0.9375, d + 1)],
        ),
    )
    yield (
        "support",
        g.allocated(
            0,
            17,
            1,
            predict=lambda d: ((1023, 1, 0) if d == 0 else (), d),
            step=lambda _, a: (0, 1, a + 1),
            offset=lambda _: 0.5,
        ),
    )
    for n in (2, 17, 65):
        yield (
            f"width{n}",
            menu(
                [((i * 23) % 17) / 8 for i in range(n)],
                [1 + i % 7 for i in range(n)],
                0.125,
            ),
        )
    tiny = float.fromhex("0x1p-1074")
    yield "small", menu([1.6, 0], [tiny, 1])
    yield "mixed", menu([0, -tiny, -3.2], [tiny, tiny, 1], 2)
    yield "large", menu([float_info.max, -float_info.max], [1, 1], float_info.max)


def graphs():
    for name, data in cases():
        yield name, data.graph
    # Four distinct roots, a shared interior node, and skip connections.
    yield (
        "forest",
        {
            "levels": [0, 4, 5, 7],
            "states": [
                (4, 0.25, 0.75, 2),
                (-1, 1, 2, 3),
                (7, 1, 1, 3),
                (0, 0, 1, 4),
                (6, 0.5, 1, 6),
                (2, 1, 1, 6),
                (-2, 1, 1, 6),
            ],
            "actions": [(1, 2), (3, 3), (1, 4), (1, 5), (2, 6), (1, 7)],
            "outcomes": [
                (1, 3, -1, 4),
                (3, 2, -0.5, 6),
                (1, 1, 0, 5),
                (1, -2, 1, 4),
                (1, 0, 1, 4),
                (1, 2, 1, 5),
                (1, 0, -1, 6),
            ],
        },
    )
