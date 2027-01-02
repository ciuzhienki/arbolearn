"""Reconstruct the inventory streams, packed replay, and projection work independently."""

import sys
from bisect import bisect
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path
from struct import pack

if not Path(__file__).with_name("replay.py").exists():
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from replay import shuffle, words

STEPS = 384
BLOCK = 32
CUTS = (31, 196, 289)
SIZES = (4, 6, 8, 16)
SPANS = (0, 8, 16, 32)
CASES = ("mix", "change", "six", "eight")
ARMS = (
    "cursor",
    "short",
    "medium",
    "full",
    "repeat",
    "static",
    "one",
    "union",
    "scan",
    "pair",
)
CONTROLS = ARMS[:4]
PARAMS = 19 * 127 + 5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def uniform(stream):
    return min(((next(stream) >> 11) + 0.5) / 2**53, 1 - 2**-53)


def dimensions(seed, task):
    require(task in CASES, "workload")
    if task in CASES[2:]:
        return [6 if task == "six" else 8] * 12
    sizes = list(SIZES) * 3
    shuffle(sizes, words(seed ^ 0x5283))
    return sizes


def schedule(seed, task):
    kinds = [(goal, rate) for goal in (0, 6, 10) for rate in (1, 4)] * 2
    shuffle(kinds, words(seed ^ 0x5282))
    for i, n in enumerate(dimensions(seed, task)):
        for j in range(BLOCK):
            k = (i + 1) % 12 if task == "change" and j >= 2 else i
            yield n, *kinds[k]


def batches(seed, task):
    stream = words(seed ^ 0x5281)
    history = {}
    stock = 6

    def draw(goal):
        nonlocal stock
        explore = next(stream) % 4 == 0
        order = (
            next(stream) % min(5, 13 - stock)
            if not goal or explore
            else min(4, max(0, goal - stock))
        )
        ticket = uniform(stream)
        limits = (0.1, 0.35, 0.7, 0.9)
        require(all(abs(ticket - p) > 1e-12 for p in limits), "ambiguous demand draw")
        demand = bisect(limits, ticket)
        sold = min(stock + order, demand)
        left = stock + order - sold
        cost = (
            0.55 * order + 0.15 * left + 0.3 * (demand - sold) + (0.2 if order else 0.0)
        )
        pair = stock, order
        history.pop(pair, None)
        history[pair] = (stock, order, left, sold - cost)
        stock = left

    for _ in range(256):
        draw(0)
    for count, goal, arrivals in schedule(seed, task):
        for _ in range(arrivals):
            draw(goal)
        require(len(history) >= count, "short replay")
        yield list(history.values())[-count:][::-1]


def features(seed):
    rng = words(seed)
    views = []
    menus = []
    for s in range(13):
        menu = list(range(min(5, 13 - s)))
        shuffle(menu, rng)
        menus.append(pack(f"<{len(menu)}i", *menu))
        views.append(
            pack(
                "<13f",
                *(1 if i == s else 0.25 * (uniform(rng) - 0.5) for i in range(13)),
            )
        )
    require(len(set(views)) == 13, "feature alias")
    return views, menus


def replay(seed, task):
    """Use stock indices for exact feature sets after checking that all views are distinct."""
    views, menus = features(seed)
    digest = sha256(pack("<QQQBddQ", 13, 5, STEPS, 1, 1.0, 0.004, 28))
    packed = []
    for batch in batches(seed, task):
        n = len(batch)
        current, actions, future, rewards = zip(*batch, strict=True)
        offsets = list(accumulate((len(menus[s]) // 4 for s in future), initial=0))
        digest.update(pack(f"<Q{n}f", n, *rewards))
        digest.update(b"".join(views[s] for s in current))
        digest.update(pack(f"<{n}iBQQ", *actions, 1, n * 13, offsets[-1]))
        digest.update(b"".join(views[s] for s in future))
        digest.update(pack(f"<{n}f{n + 1}Q", *([0.95] * n), *offsets))
        digest.update(b"".join(menus[s] for s in future))
        packed.append((n, set(current + future), offsets[-1]))
    return digest.hexdigest(), packed


def choose(rows, start, arm, spans):
    n = rows[start][0]
    if arm in CONTROLS:
        return SPANS[CONTROLS.index(arm)], 0
    if arm == "repeat":
        return 0, 0
    if arm == "static":
        return spans[SIZES.index(n)], 0
    length = {"pair": 2, "resume": 2, "one": 1, "union": 2, "scan": BLOCK}[arm]
    if n >= 13:
        return BLOCK, 0
    tests = [r[1] for r in rows[start : start + length]]
    distinct = len(set.union(*tests))
    maximum = max(map(len, tests))
    if arm == "one":
        span = 0 if maximum > n else (8 if maximum == n else BLOCK)
    elif arm == "union":
        span = 0 if distinct > n else BLOCK
    elif maximum > n:
        span = 0
    else:
        span = BLOCK if distinct <= n else 8
    return span, length * 2 * n


def ledger(rows, arm, spans):
    fields = "checks lookups tables indexed refreshes hidden heads payload restored"
    counts = dict.fromkeys(fields.split(), 0)
    counts["decisions"] = []
    cuts = CUTS if arm == "resume" else ()
    for first in range(0, STEPS, BLOCK):
        span, reads = choose(rows, first, arm, spans)
        n = rows[first][0]
        end = first + BLOCK
        splits = [first, *(t for t in cuts if first < t < end), end]
        counts["restored"] += len(splits) - 2
        for start, stop in pairwise(splits):
            counts["checks"] += reads
            counts["decisions"].append(span)
            if not span:
                counts["hidden"] += 3 * n * (stop - start)
                counts["heads"] += sum(
                    n + 2 * slots for _, _, slots in rows[start:stop]
                )
                continue
            while start < stop:
                limit = (start // span + 1) * span
                size = len(set.union(*(r[1] for r in rows[start:limit])))
                slots = 2 * n * (limit - start)
                active = min(stop, limit) - start
                refreshes = 1 + (start + active - 1) // 28 - start // 28
                projected = size * (active + refreshes)
                counts["lookups"] += slots
                counts["tables"] += 1
                counts["indexed"] += active
                counts["refreshes"] += refreshes
                counts["hidden"] += projected
                counts["heads"] += 5 * projected
                floats = (13 + 127 + 10) * size + PARAMS
                payload = 4 * floats + 8 * (slots + limit - start + 1)
                counts["payload"] = max(counts["payload"], payload)
                start = limit
    return counts


@lru_cache(maxsize=700)
def sample(seed, task, spans):
    identity, rows = replay(seed, task)
    arms = (*ARMS, "resume") if spans else CONTROLS
    return identity, {arm: ledger(rows, arm, spans) for arm in arms}
