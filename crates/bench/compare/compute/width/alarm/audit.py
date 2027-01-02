"""Rebuild a sample using sets of squares, another generator, and exact fractions."""

from fractions import Fraction
from functools import cache

from records import require

MOD = 2**64
UNIT = 2**32
SIDES = {0, 7}
KING = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
HEX = [(i, j) for i, j in KING if i + j not in (-2, 2)]


def words(seed):
    s = []
    for j in range(1, 5):
        a = (seed + 0x9E3779B97F4A7C15 * j) % MOD
        b = ((a ^ (a >> 30)) * 0xBF58476D1CE4E5B9) % MOD
        c = ((b ^ (b >> 27)) * 0x94D049BB133111EB) % MOD
        s.append(c ^ (c >> 31))
    while True:
        a, b, c, d = s
        v = (a + d) % MOD
        yield (((v << 23) | (v >> 41)) + a) % MOD
        y = d ^ b
        s = [a ^ y, b ^ c ^ a, (c ^ a ^ (b << 17)) % MOD, ((y << 45) | (y >> 19)) % MOD]


def rim(a):
    return a // 8 in SIDES or a % 8 in SIDES


@cache
def near(a, hexagonal=False):
    r, c = divmod(a, 8)
    return {
        8 * (r + i) + c + j
        for i, j in (HEX if hexagonal else KING)
        if 0 <= r + i < 8 and 0 <= c + j < 8
    }


def captures(a, own, rival):
    flips = set()
    for i, j in KING:
        chain = set()
        r, c = divmod(a, 8)
        r += i
        c += j
        while 0 <= r < 8 and 0 <= c < 8:
            z = r * 8 + c
            if z not in rival:
                if z in own:
                    flips |= chain
                break
            chain.add(z)
            r += i
            c += j
    return flips


def chains(stones):
    rest = stones.copy()
    while rest:
        frontier = {rest.pop()}
        group = set()
        while frontier:
            a = frontier.pop()
            group.add(a)
            found = near(a, True) & rest
            rest -= found
            frontier |= found
        yield group


def won(stones, side):
    return any(SIDES <= {divmod(x, 8)[side] for x in group} for group in chains(stones))


def features(a, own, rival, previous):
    x, y = divmod(a, 8)
    z = divmod(previous, 8) if previous is not None else (x, y)
    return (
        (x - 3.5) ** 2 + (y - 3.5) ** 2,
        (x - z[0]) ** 2 + (y - z[1]) ** 2,
        len(own & near(a)),
        len(rival & near(a)),
    )


def criterion(a, game, side, mode, own, rival, previous):
    r, c = divmod(a, 8)
    if mode in (1, 2, 7):
        return int(rim(a)) * (-1 if mode == 7 else 1)
    if mode in (3, 6):
        return len(own & near(a)) - len(rival & near(a))
    if mode == 4 and previous is not None:
        return -abs(r - previous // 8) - abs(c - previous % 8)
    if mode == 5:
        if game:
            return len(own & near(a, True)) + int((r, c)[side] in SIDES)
        return len(captures(a, own, rival))
    if mode == 8:
        return int(abs(r - c) <= 1)
    if mode == 9:
        if game:
            return sum(bool(chain & near(a, True)) for chain in chains(rival))
        flips = captures(a, own, rival)
        return -sum(
            bool(captures(i, rival - flips, own | flips | {a}))
            for i in set(range(64)) - own - rival - {a}
        )
    return 0


def ratios(legal, own, rival, last, action):
    m = len(legal)
    rank = legal.index(action)
    mass = (MOD - rank + m - 1) // m
    p = Fraction(mass, MOD)
    scores = [features(a, own, rival, last) for a in legal]

    def factor(indices):
        q = Fraction(1, 4 * m) + (
            Fraction(3, 4 * len(indices)) if rank in indices else 0
        )
        return q / p

    for column in zip(*scores, strict=True):
        for cutoff in (0, (m - 1) // 4):
            for high in (True, False):
                order = sorted(range(m), key=column.__getitem__, reverse=high)
                value = column[order[cutoff]]
                yield factor(
                    set(order[:cutoff])
                    | {i for i, x in enumerate(column) if x == value}
                )
    yield factor({i for i, a in enumerate(legal) if rim(a)} or set(range(m)))


def alarms(seq):
    for i in range(11):
        start = i if i < 9 else 0
        stop = i + 1 if i < 9 else 9
        experts = 1 if i == 10 else 16
        active = [0] * experts
        capital = (stop - start) * experts
        alarm = 0
        for j, row in enumerate(seq):
            if j < start:
                continue
            cash = UNIT if j < stop else 0
            for k in range(experts):
                f = row[-1] if i == 10 else row[k]
                active[k] = (active[k] + cash) * f.numerator // f.denominator
            total = sum(active) + experts * max(0, stop - j - 1) * UNIT
            if total >= 40 * UNIT * capital:
                alarm = j + 1
                break
        yield alarm


def check(game, mode, c, record, inputs):
    seat, onset, seed = inputs
    require(c == onset % 9, "start")
    rng = words(seed)
    board = [set(), set()] if game else [{28, 35}, {27, 36}]
    seq = []
    steps = []
    sizes = []
    last = None
    end = False
    passes = 0
    for i, x in enumerate(record.path):
        require(not end and len(seq) < 24, "late move")
        side = i % 2
        watched = side == seat % 2
        own, rival = board[side], board[1 - side]
        vacant = set(range(64)) - own - rival
        legal = (
            sorted(vacant)
            if game
            else sorted(a for a in vacant if captures(a, own, rival)) or [64]
        )
        coin, pick = next(rng), next(rng)
        choices = legal
        if (
            len(legal) > 1
            and len(seq) >= c
            and (watched if mode != 1 else not watched)
            and (mode != 6 or not coin % 2)
        ):
            scores = {
                a: criterion(a, game, side, mode, own, rival, last) for a in legal
            }
            best = max(scores.values())
            choices = [a for a in legal if scores[a] == best]
        require(choices[pick % len(choices)] == x, "action")
        if watched and len(legal) > 1:
            seq.append(tuple(ratios(legal, own, rival, last, x)))
            steps.append(i)
            sizes.append(len(legal))
        if x == 64:
            passes += 1
            end = passes == 2
            continue
        if not game:
            flips = captures(x, own, rival)
            own |= flips
            rival -= flips
        own.add(x)
        last = x
        passes = 0
        end = game and won(own, side)
    require(end or len(seq) == 24, "missing move")
    require(
        tuple(steps) == record.steps and tuple(sizes) == record.sizes, "opportunities"
    )
    require(bytes(alarms(seq)) == record.alarms, "alarm times")
