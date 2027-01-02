"""Analytic controls. These constructions cannot trigger training."""

from fractions import Fraction as F
from math import comb

from operator_q import backup, model, require, row, solve, sweep


def compensated():
    # Include one paying self transition, one live departure, and one terminal.
    gamma = F(15, 16)
    scaled = F(255, 256)
    bank = [(0, F(-1, 4), False), (1, F(1, 2), False), (0, F(3, 2), True)]
    slowed = [(0, 0, False)] * (16 * len(bank)) + [
        (i, r * F(17, 16), d) for i, r, d in bank
    ]
    old = row(0, bank, gamma)
    new = row(0, slowed, scaled)
    require(old.paid_loops == new.paid_loops == 1, "paid self transition")
    require(old.loops == 1 and new.loops == 49, "terminal with the same ID")
    require(
        old.reward == 16 * new.reward and 1 - old.d == 16 * (1 - new.d),
        "waiting coefficient",
    )
    require(
        dict(old.other) == {k: 16 * p for k, p in new.other}, "external coefficients"
    )
    for v in ((0, 0), (F(1, 3), F(-1, 5)), (-7, 12)):
        require(old.repeat(v) == new.repeat(v), "changed decision input")
    return len(bank), len(slowed), old.repeat((0, 0)), new.repeat((0, 0))


def chain(p):
    gamma = F(99, 100)
    terminal = F(3, 8)

    def move(i):
        return [(i, 0, False)] * p.numerator + [
            (max(0, i - 1), int(i == 0), i == 0)
        ] * (p.denominator - p.numerator)

    states = [((0, 1), {0: [(i, terminal, True)], 1: move(i)}) for i in range(6)]
    bank = model(states)
    answer = solve(bank, [1] * 6)
    closed = (1 - p) / (1 - p * gamma)
    closed *= ((1 - p) * gamma / (1 - p * gamma)) ** 5
    require(answer[-1] == closed and min(answer) > terminal, "known optimum")
    output = []
    for mode in ("D", "R"):
        v = (F(0),) * 6
        for k in range(1, 301):
            v, winners = sweep(bank, v, mode)
            if winners == ((1,),) * 6:
                require(mode == "D" or v == answer, "wrong eliminated value")
                output.append((p, mode, k, answer[-1], answer[-1] - v[-1]))
                break
        else:
            raise ArithmeticError("missing correct policy")
    return output


def biased(n):
    # At eight samples the expected G label still reverses the order. The expected R label does not.
    gamma, pay, stay = F(19, 20), F(1, 10), F(4, 5)
    repeat, restored, wrong = F(0), F(0), F(0)
    direct, direct_wrong = F(0), F(0)
    for k in range(n + 1):
        mass = comb(n, k) * stay**k * (1 - stay) ** (n - k)
        events = [(0, pay, i >= k) for i in range(n)]
        waiting = row(0, events, gamma)
        retiring = row(0, [(0, 1, True)], gamma)
        leave, hold = backup(0, (retiring, waiting), (0,), True)
        once = waiting.reward + waiting.d * max(hold, leave)
        require((hold > leave) == (once > leave), "changed optimum")
        repeat += mass * hold
        restored += mass * once
        wrong += mass * (hold > leave)
        direct += mass * waiting.one(0, (1,))
        direct_wrong += mass * (solve(((retiring, waiting),), (1,))[0] > 1)
    require(direct == F(43, 50) and wrong == direct_wrong, "frozen bank")
    return n, repeat, restored, wrong, direct, direct_wrong


def delay():
    graph = model(
        [
            ((0, 1), {0: [(0, F(1, 10), False)], 1: [(1, 0, False)]}),
            ((0,), {0: [(2, 1, False)]}),
            ((0,), {0: [(1, 1, False)]}),
        ]
    )
    low = solve(graph, (0, 0, 0))[0]
    high = solve(graph, (1, 0, 0))[0]
    require(low == 10 and high == 99, "counterexample values")
    result = []
    for mode in ("D", "R"):
        v = (F(0),) * 3
        for k in range(1, 65):
            v, winners = sweep(graph, v, mode)
            if winners[0] == (1,):
                result.append((mode, k, low, high, high - low))
                break
        else:
            raise ArithmeticError("missing reversal")
    return result


def examples():
    compensated()
    return {
        "chain": [line for p in (F(0), F(7, 8), F(15, 16)) for line in chain(p)],
        "delay": delay(),
        "bias": [biased(n) for n in (1, 2, 4, 8, 16, 32, 64)],
    }
