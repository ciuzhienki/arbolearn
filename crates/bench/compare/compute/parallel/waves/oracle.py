"""Recompute the two-panel waves experiment with Python 3.11+ and no packages.

Run python3 -BS oracle.py CELLS LOG, with both panels concatenated in order.
For recorded runs use the following command in this directory.

    python3 -BS capture.py cells | python3 -BS oracle.py - RUN/paired.txt.gz

Use --quick for one warm-up and one measured pair per development cell.
Regret and return totals use ticks. Divide ticks by 32 for model units.
The timing intervals condition on the maps. Roots on one map share rewards and transitions.

Each sampled lane replays the default search, the fixed control, K, and both flat rollouts. Each disagreement line identifies the cell, lane, method, CPU and GPU actions, their returns, and the best return. The primary test requires exact agreement among the candidate, Serial, and host K, even on a true tie.
"""

import argparse
import gzip
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate, groupby, product
from math import comb, exp, isfinite, log, sqrt
from pathlib import Path
from statistics import median

MASK = (1 << 32) - 1
WORD = (1 << 64) - 1
GOLD = 0x9E3779B97F4A7C15


def require(condition, *where):
    if not condition:
        raise ValueError(" ".join(map(str, where)))


def splitmix(x):
    x = (x + GOLD) & WORD
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & WORD
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & WORD
    return x ^ (x >> 31)


def words(seed):
    def turn(x, k):
        return ((x >> (64 - k)) | (x << k)) & WORD

    a, b, c, d = [splitmix(seed + i * GOLD) for i in range(4)]
    while True:
        yield (turn((a + d) & WORD, 23) + a) & WORD
        a, b, c, d = a ^ b ^ d, a ^ b ^ c, c ^ a ^ ((b << 17) & WORD), turn(d ^ b, 45)


def index(stream, n):
    while True:
        result, low = divmod(next(stream) * n, 1 << 64)
        if low >= (1 << 64) % n:
            return result


def starts(seed, count):
    ids = list(range(count))
    stream = words(seed + 0xA03218B300000000)
    while ids:
        i = index(stream, len(ids))
        ids[i], ids[-1] = ids[-1], ids[i]
        yield ids.pop(), next(stream) & MASK


def mix(x):
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & MASK
    x = ((x ^ (x >> 15)) * 0x846CA68B) & MASK
    return x ^ (x >> 16)


def ticket(key, draw, total):
    x = key ^ 0xA511E9B3 ^ ((draw + 1) * 0x9E3779B9 & MASK)
    for retry in range(total):
        y = mix(x ^ mix(retry))
        if y >= (1 << 32) % total:
            return y % total
    raise ValueError("ticket exhausted")


def distance(x, y):
    a, b = abs(x % 8 - y % 8), abs(x // 8 - y // 8)
    return min(a, 8 - a) + min(b, 4 - b)


def adjacent(pos):
    y, x = divmod(pos, 7)
    return tuple(
        7 * ((y + i) % 7) + (x + j) % 7 for i, j in ((-1, 0), (0, 1), (1, 0), (0, -1))
    )


NEAR = list(map(adjacent, range(49)))
DIST = [[distance(i, j) for j in range(32)] for i in range(32)]


class Game:
    """The value of a position always belongs to its mover, including in DP."""

    def __init__(self, w, seed):
        self.w = w
        self.duel = w == 4
        self.sign = -1 if self.duel else 1
        self.horizon = 6 if self.duel else 8
        self.pairs = [
            (x, y)
            for x, y in product(range(49 if self.duel else 32), repeat=2)
            if not self.duel or x != y
        ]
        self.tiles = [
            (splitmix((seed << 32) | (w << 24) | i) >> 60) & (7 if self.duel else 15)
            for i in range(49 if self.duel else 256)
        ]
        self.rows = {None: (((0, None),) * w, (1,) * w, 0)}
        self.q = []
        # Backward recursion uses only the public game rules and exact integer ticks.
        future = {None: 0}
        for t in reversed(range(self.horizon)):
            layer = {None: 0}
            for x, y in self.pairs:
                state = (t, x, y)
                q = tuple(
                    gain + self.sign * future[nxt] for gain, nxt in self.moves(*state)
                )
                layer[state] = max(q)
                if t == 0:
                    self.q.append(q)
            future = layer

    def moves(self, t, x, y):
        if self.duel:
            for a in NEAR[x]:
                gain = self.tiles[a] + 16 * (a == y)
                yield gain, None if a == y or t == 5 else (t + 1, y, a)
        else:
            for a in range(32):
                fare = self.tiles[t * 32 + a] - 8
                loss = 2 * DIST[y][a] + max(0, 6 - 2 * DIST[x][a]) + 4 * (a == y)
                yield fare - loss, None if t == 7 else (t + 1, y, a)

    def row(self, state):
        if state not in self.rows:
            t, _, y = state
            moves = tuple(self.moves(*state))
            estimates = []
            for gain, nxt in moves:
                if self.duel and nxt is not None:
                    gain = -16 if nxt[2] in NEAR[y] else gain - (6 if t % 2 == 0 else 0)
                estimates.append(gain)
            rank = {
                v: i
                for i, v in reversed(list(enumerate(sorted(estimates, reverse=True))))
            }
            levels = (6, 3, 2, 1) if self.duel else (32, 16, 8, 4, 2) + (1,) * 27
            weights = tuple(levels[rank[v]] for v in estimates)
            self.rows[state] = moves, weights, max(estimates)
        return self.rows[state]


def flat(game, state, key, budget, depth):
    """Rebuild the ordered remainder, then compare path means in integer ticks."""
    paths = budget // depth
    _, weights, _ = game.row(state)
    order = list(range(game.w))
    for i in range(paths % game.w):
        peak = max(weights[a] for a in order[i:])
        ties = [j for j in range(i, game.w) if weights[order[j]] == peak]
        j = ties[ticket(key, i * depth, len(ties))]
        order[i], order[j] = order[j], order[i]
    sums = Counter()
    counts = Counter()
    for path in range(paths):
        first = order[path % game.w]
        pos = state
        sign = 1
        for step in range(depth):
            moves, prior, _ = game.row(pos)
            a = first
            if step:
                draw = ticket(key, path * depth + step, sum(prior))
                a = next(j for j, r in enumerate(accumulate(prior)) if r > draw)
            gain, pos = moves[a]
            sums[first] += sign * gain
            sign *= game.sign
        sums[first] += sign * game.row(pos)[2]
        counts[first] += 1
    # Both menus have equal counts among sampled moves, including a short prefix.
    require(len(set(counts.values())) == 1, "unexpected partial flat round")
    return max(counts, key=lambda a: (sums[a], -a))


def allot(weights, credits, key, slot):
    """Locate individual systematic points in half-open integer intervals."""
    shift = 1 + 2 * (mix(key ^ ((slot + 1) * 0x9E3779B9 & MASK)) >> 16)
    total = sum(weights)
    counts = [0] * len(weights)
    stop = 0
    j = 0
    for a, w in enumerate(weights):
        stop += w * credits * 131072
        while (shift + j * 131072) * total < stop:
            counts[a] += 1
            j += 1
    require(j == credits, "missing systematic point")
    return counts


def optimal(scores, weights, draws):
    """Bisect in payoff units. This solver never takes the worker's Newton steps."""
    coefficient = 8 / sqrt(draws)
    total = sum(weights)
    left = max(scores)
    right = left + coefficient
    for _ in range(60):
        middle = (left + right) / 2
        if middle in (left, right):
            break
        if sum(w / (middle - q) for w, q in zip(weights, scores)) * coefficient > total:
            left = middle
        else:
            right = middle
    raw = [w / (right - q) for w, q in zip(weights, scores)]
    mass = sum(raw)
    probs = [p / mass for p in raw]
    return probs, sum(p * q for p, q in zip(probs, scores))


def recursive(game, state, key, budget, levels, inspect):
    """Count every node. Revalue only sampled roots in the mover's coordinates."""
    padding = slot = 0
    policy = [0.0] * game.w
    largest = 0
    result = {}

    def visit(pos, size, depth):
        nonlocal padding, slot, largest
        levels[depth] += 1
        largest = max(depth, largest)
        address = slot
        slot += 1
        if size == 1:
            return game.row(pos)[2] if inspect else None
        moves, weights, estimate = game.row(pos)
        counts = allot(weights, size - 1, key, address)
        alive = [a for a, count in enumerate(counts) if count]
        scores = []
        if pos is None:
            padding += len(alive)
        for a in alive:
            r, nxt = moves[a]
            value = visit(nxt, counts[a], depth + 1)
            if inspect:
                scores.append(r + game.sign * value)
        require(slot == address + size, "wrong subtree size")
        if depth == 0:
            result["counts"] = counts
        if inspect:
            probabilities, expected = optimal(
                scores, [weights[a] for a in alive], size - 1
            )
            if depth == 0:
                for a, p in zip(alive, probabilities):
                    policy[a] = p
                result.update(policy=policy, expected=expected / 32)
            return (estimate + (size - 1) * expected) / size
        return None

    value = visit(state, budget + 1, 0)
    if inspect:
        result["value"] = value / 32
    return result, largest, padding


class Node:
    def __init__(self, game, state):
        self.moves, weights, self.initial = game.row(state)
        total = sum(weights)
        self.priors = tuple(w / total for w in weights)
        self.count = [0] * game.w
        self.q = [0.0] * game.w
        self.children = {}

    def choose(self, sigma, puct):
        if not self.children:
            return self.priors.index(max(self.priors))
        n = sum(self.count)
        total = sum(self.priors[i] for i in self.children)
        if puct:
            # C and the initial value penalty are both expressed in ticks.
            seen = sum(i * q for i, q in zip(self.count, self.q))
            unseen = (self.initial + seen) / (n + 1) - 32 * 0.2 * sqrt(total)

            def index_score(i):
                prior = self.priors[i]
                q = self.q[i] if self.count[i] else unseen
                return (
                    q + 32 * 0.4 * sqrt(n + 1) * prior / (1 + self.count[i]),
                    prior,
                    -i,
                )

            return max(range(len(self.q)), key=index_score)
        # Tracking uses one vote for the forecast, then a conditional prior mean.
        seen = sum(self.priors[i] * self.q[i] for i in self.children) / total
        unknown = (self.initial + n * seen) / (n + 1)
        q = [v if m else unknown for v, m in zip(self.q, self.count)]
        peak = max(q)
        slope = sqrt(max(self.count)) / sigma
        weights = [w * exp((v - peak) * slope) for w, v in zip(self.priors, q)]
        mass = sum(weights)
        return max(
            range(len(q)),
            key=lambda a: (
                weights[a] / mass * (n + 1) - self.count[a],
                self.priors[a],
                -a,
            ),
        )


def halving(game, state, budget, method="T16"):
    """Apply each root cut after the preceding full round of visits."""
    root = Node(game, state)
    width = 4 if method == "T4" else 16
    shortlist = sorted(range(game.w), key=lambda a: -root.priors[a])[:width]
    live = shortlist
    nominal = budget // (len(live) - 1).bit_length()
    errors = 0
    sigma = 32e-8
    spent = 0

    # Rank the affine expression exactly over its binary64 inputs. A single rounded sum can conceal a strict order even between equal priors.
    base = {a: Fraction(log(root.priors[a])) for a in shortlist}
    slope = Fraction(0)

    def rank(a):
        return base[a] + slope * Fraction(root.q[a]), root.priors[a], -a

    def expand(node, a):
        nonlocal errors
        gain, child = node.moves[a]
        if a not in node.children:
            new = Node(game, child)
            node.children[a] = new
            sample = gain + game.sign * new.initial
            errors += (sample - node.initial) ** 2
        else:
            old = node.children[a]
            sample = gain + game.sign * expand(old, old.choose(sigma, method == "P16"))
        node.count[a] += 1
        node.q[a] += (sample - node.q[a]) / node.count[a]
        return sample

    while spent < budget:
        limit = (
            budget
            if len(live) == 2
            else min(budget, spent + len(live) * max(1, nominal // len(live)))
        )
        while spent < limit:
            least = min(root.count[i] for i in live)
            a = max((i for i in live if root.count[i] == least), key=rank)
            expand(root, a)
            spent += 1
            sigma = max(32e-8, sqrt(errors / (2 * spent)))
            slope = Fraction(sqrt(max(root.count)) / sigma)
        if spent < budget:
            live = sorted(live, key=rank, reverse=True)[: len(live) // 2]
    return max(shortlist, key=lambda a: (root.count[a], rank(a)))


@dataclass(frozen=True)
class Cell:
    key: str
    width: int
    budget: int
    lanes: int
    seed: int

    @property
    def shape(self):
        return self.width, self.budget, self.lanes


@dataclass
class Result:
    pairs: list
    quality: list
    same: list


def vector(field, kind=int):
    return list(map(kind, field.split(",")))


def payload(w, b, n):
    """Logical device bytes for one planner. Runtime pools and alignment are excluded."""
    states, p = (6 * 49 * 48 + 1, 2) if w == 4 else (8 * 32 * 32 + 1, 1)
    slots = n * (b + 1)
    table = states * (4 * (2 * w + 1) + 8 * (w + 1))
    packed = states * (4 * (w + 2) + 8 * (w * (1 + p) + w + p))
    tree = slots * (4 * (6 + w) + 8 * (1 + 3 * p + w))
    report = n * (4 * (6 + 2 * w) + 8 * (3 + 2 * w + 2 * p + w * p))

    def device(ranks):
        # Each root contributes three integers, the cuts, and the shortlist.
        cuts = 1 if ranks == 4 else (2 if b == 32 else 3)
        inputs = 4 * (13 + n * (3 + 2 * cuts + ranks)) + 8 * 3
        return packed, inputs, tree, report, 4 * n

    result = {
        "T16": device(min(w, 16)),
        "C": device(4),
        "K": (table, 8 * n, 36 * slots, n * (8 * (w + 2) + 4), 0),
    }
    for h in (4, 8):
        result["F" + str(h)] = (table, 8 * n, n * (4 * w + 8 * (b // h)), 4 * n, 0)
    return result


def check_layout(game, c, rows, levels, padding):
    (model,) = rows["model"]
    w, b, n = c.shape
    states = len(game.pairs) * game.horizon + 1
    map_bytes = states * (16 * w + 12)
    dp_bytes = 4 * states + 8 * len(game.pairs) * w
    a, m, size, build, solve, edges, workspace, pack, pad = map(int, model[:-1])
    require(
        (a, m, size, edges, workspace, pad)
        == (w, b, map_bytes, (states - 1) * w, dp_bytes, padding),
        c.key,
        "map or DP",
    )
    require(min(build, solve, pack) > 0, c.key, "host setup")
    (layout,) = rows["layout"]
    storage, k, scratch, f4, f8, launches, height, *setup = map(int, layout)
    slots = n * (b + 1)
    memory = payload(w, b, n)
    paths = [sum(memory[name][1:]) for name in ("F4", "F8")]
    require(
        (storage, k, scratch)
        == (memory["T16"][2], memory["K"][2], sum(memory["K"][1:])),
        c.key,
        "tree bytes",
    )
    require(
        [f4, f8] == paths and launches == 3 and len(setup) == 4 and min(setup) > 0,
        c.key,
        "flat buffers or setup",
    )
    # Ties increase the minimum sum of weights, so a strict order bounds every row.
    peak, denominator = (6, 12) if w == 4 else (32, 89)
    credits, bound = b + 1, 0
    while credits > 1:
        credits = ((credits - 1) * peak + denominator - 1) // denominator
        bound += 1
    require(
        max(levels) <= height <= bound and sum(levels.values()) == slots,
        c.key,
        "depth bound",
    )
    require(
        vector(model[-1]) == [levels[i] for i in range(height + 1)],
        c.key,
        "depth totals",
    )
    require(
        [name for name, _ in rows["check"]] == ["Serial", "Waves", "Block"]
        and all(0 <= float(v) <= 1e-10 for _, v in rows["check"]),
        c.key,
        "device agreement",
    )
    require(len(rows["cpu"]) == 4, c.key, "host repeats")
    for rep, entry in enumerate(rows["cpu"]):
        require(
            int(entry[0]) == rep and len(entry) == 7 and min(map(int, entry[1:])) >= 0,
            c.key,
            "host clock",
        )


def paired(c, clock, key, repeats, extra):
    stream = words(key + 0x7342FE3B00000000)
    k = 10 + int(extra)
    methods = list(range(k))
    require(len(clock) == 2 * k * (repeats + 1), c.key, "number of clocks")
    elapsed = []
    for group in range(repeats + 1):
        for i in range(k - 1, 0, -1):
            j = index(stream, i + 1)
            methods[i], methods[j] = methods[j], methods[i]
        pair = [0] * k
        for turn, order in enumerate((methods, methods[::-1])):
            for j, method in enumerate(order):
                *header, ns = map(int, clock[(2 * group + turn) * k + j])
                require(
                    header == [group, turn, j, method] and ns > 0,
                    c.key,
                    "clock",
                    group,
                    turn,
                    j,
                )
                pair[method] += ns
        if group:
            elapsed.append(pair)
    return elapsed


def controls(c, rows, quick):
    w, b, n = c.shape
    fixed = bool(rows["fixed"])
    require(fixed or quick, c.key, "missing fixed control")
    extra = fixed and (w, b) != (4, 128)
    if fixed:
        ((name, ns),) = rows["fixed"]
        require(
            name
            == {(4, 32): "P16", (4, 128): "T16", (32, 32): "T4", (32, 128): "T4"}[w, b]
            and (int(ns) > 0 if extra else int(ns) == 0),
            c.key,
            "fixed method",
        )
    methods = list(range(6)) + ([10] if extra else [])
    require(
        len(rows["root"]) == n and len(rows["answer"]) == len(methods),
        c.key,
        "answer count",
    )
    gpu = []
    flips = []
    for method, (j, reported, actions) in zip(methods, rows["answer"]):
        picks = vector(actions)
        require(
            int(j) == method and len(picks) == n and all(0 <= a < w for a in picks),
            c.key,
            "GPU",
            j,
        )
        gpu.append(picks)
        flips.append(int(reported))
    require(flips[4:6] == [0, 0], c.key, "flat flips")
    if fixed and not extra:
        gpu.append(gpu[0])
        flips.append(flips[0])
    return fixed, extra, gpu, flips


def verify(game, c, rows, samples, quick):
    w, b, n = c.shape
    fixed, extra, gpu, flips = controls(c, rows, quick)
    reported = flips.copy()
    # Use the same spread of lane numbers even if answers or times change.
    count = n if not samples else min(n, samples)
    subset = {j * (n - 1) // max(1, count - 1) for j in range(count)}
    levels = Counter()
    hits = Counter()
    covered = visited = before = after = 0
    regret = Counter()
    returns = Counter()
    large = Counter()
    worst = Counter()
    relative = Counter()
    depth_sum = 0
    max_flip = Counter()
    error = 0.0
    padding = 0
    origin = starts(c.seed, len(game.pairs))
    first_key = None
    for lane, row in enumerate(rows["root"]):
        i, key = next(origin)
        if lane == 0:
            first_key = key
        require(tuple(map(int, row[:3])) == (lane, i, key), c.key, lane, "start")
        q, decisions, depth, v, visits, policy, mean, value, *more = row[3:]
        require(len(more) == int(fixed), c.key, lane, "fixed action count")
        q = vector(q)
        choices = vector(decisions)
        visits = vector(visits)
        policy = vector(policy, float)
        require(
            q == list(game.q[i])
            and len(choices) == 6
            and all(0 <= a < w for a in choices),
            c.key,
            lane,
            "Q or picks",
        )
        state = (0, *game.pairs[i])
        _, prior, estimate = game.row(state)
        require(
            choices[:2] == [prior.index(max(prior)), q.index(max(q))],
            c.key,
            lane,
            "host baselines",
        )
        require(
            len(policy) == w
            and all(isfinite(x) and x >= 0 for x in policy)
            and abs(sum(policy) - 1) < 1e-12
            and choices[3] == policy.index(max(policy)),
            c.key,
            lane,
            "policy",
        )
        require(
            float(v) == float(value)
            and abs(float(v) * (b + 1) - b * float(mean) - estimate / 32) < 1e-10,
            c.key,
            lane,
            "prediction vote",
        )
        result, highest, sink_edges = recursive(
            game, state, key, b, levels, lane in subset
        )
        padding += sink_edges
        depth_sum += highest
        require(
            highest == int(depth)
            and visits == result["counts"]
            and all((p > 0) == (v > 0) for p, v in zip(policy, visits)),
            c.key,
            lane,
            "allocation",
        )
        best_seen = max(q[j] for j, m in enumerate(visits) if m)
        covered += best_seen == max(q)
        visited += sum(m > 0 for m in visits)
        before += max(q) - best_seen
        after += best_seen - q[choices[3]]
        if lane in subset:
            diff = max(
                abs(float(value) - result["value"]),
                abs(float(mean) - result["expected"]),
                max(abs(x - y) for x, y in zip(policy, result["policy"])),
            )
            require(diff <= 1e-10, c.key, lane, "K", diff)
            error = max(error, diff)
            require(choices[2] == halving(game, state, b), c.key, lane, "T")
            for h, a in zip((4, 8), choices[4:]):
                require(a == flat(game, state, key, b, h), c.key, lane, "flat", h)
        if fixed:
            action = int(more[0])
            require(
                0 <= action < w and (extra or action == choices[2]),
                c.key,
                lane,
                "fixed CPU action",
            )
            if lane in subset and extra:
                chosen = halving(game, state, b, rows["fixed"][0][0])
                require(action == chosen, c.key, lane, "fixed replay")
            choices.append(action)
        for j, host in enumerate((2, 3, 3, 3, 4, 5, 6)[: len(gpu)]):
            picked = gpu[j][lane]
            if picked != choices[host]:
                flips[j] -= 1
                max_flip[len(choices) + j] = max(
                    max_flip[len(choices) + j], q[choices[host]] - q[picked]
                )
                print(
                    "flip",
                    c.key,
                    lane,
                    j if j < 6 else 10,
                    choices[host],
                    picked,
                    q[choices[host]],
                    q[picked],
                    max(q),
                )
            if host == 3:
                require(
                    max(policy) - policy[picked] <= 1e-11, c.key, lane, "GPU policy", j
                )
        for j, pick in enumerate(choices + [p[lane] for p in gpu]):
            loss = max(q) - q[pick]
            hits[j] += loss == 0
            regret[j] += loss
            returns[j] += q[pick]
            large[j] += loss >= 4
            if fixed:
                extra_loss = q[gpu[-1][lane]] - q[pick]
                worst[j] = max(worst[j], extra_loss)
                relative[j] += extra_loss >= 4
    require(not any(flips), c.key, "reported changes")
    check_layout(game, c, rows, levels, padding)
    pairs = paired(c, rows["clock"], first_key, 1 if quick else 16, extra)
    require(before + after == regret[3], c.key, "regret split")
    print("checked", c.key, n, len(subset), f"{error:.4g}")
    print(
        "coverage",
        c.key,
        visited,
        covered,
        before,
        after,
        padding,
        max(levels),
        depth_sum,
        *[levels[i] for i in range(len(vector(rows["model"][0][-1])))],
    )
    changes = [0] * len(choices) + reported
    quality = [
        (
            hits[j],
            regret[j],
            k,
            returns[j],
            large[j],
            max_flip[j],
            worst[j],
            relative[j],
        )
        for j, k in enumerate(changes)
    ]
    return Result(
        pairs, quality, [gpu[j] == gpu[1] and reported[1] == 0 for j in (2, 3)]
    )


def report(groups, quick):
    cpu = ("prior", "dp", "cpuT", "cpuK", "cpu4", "cpu8")
    gpu = ("gpuT", "serial", "waves", "block", "gpu4", "gpu8")
    print(
        "bytes width budget lanes method model inputs workspace outputs temporary total"
    )
    for shape in sorted(groups):
        for name, sizes in payload(*shape).items():
            print("B", *shape, name, *sizes, sum(sizes))
    print(
        "quality width budget lanes method starts hits regret_ticks hit_rate mean_regret_ticks host_flips return_ticks losses_ge4 max_flip_loss worst_extra_vs_C extra_ge4_vs_C mean_return_ticks"
    )
    for shape, panels in sorted(groups.items()):
        n = shape[2] * len(panels)
        fixed = len(panels[0].quality) == 14
        names = cpu + ("cpuFixed",) + gpu + ("gpuFixed",) if fixed else cpu + gpu
        require(
            all(len(r.quality) == len(names) for r in panels), "inconsistent controls"
        )
        for i, name in enumerate(names):
            rows = [r.quality[i] for r in panels]
            hits, losses, flips, returns, large = map(
                sum, zip(*(row[:5] for row in rows))
            )
            max_flip = max(row[5] for row in rows)
            worst = max(row[6] for row in rows) if fixed else "-"
            relative = sum(row[7] for row in rows) if fixed else "-"
            print(
                "Q",
                *shape,
                name,
                n,
                hits,
                losses,
                f"{hits / n:.9f}",
                f"{losses / n:.12g}",
                flips,
                returns,
                large,
                max_flip,
                worst,
                relative,
                f"{returns / n:.12g}",
            )
    if quick:
        print("Development data only. No confidence intervals or speed claims.")
        return
    print("time width budget lanes method median_pair_ns batch_ns")
    for shape, panels in sorted(groups.items()):
        for method in range(11):
            # In Tag with 128 transitions C is T16. Both use the original times.
            slot = 0 if method == 10 and shape[:2] == (4, 128) else method
            duration = median(row[slot] for panel in panels for row in panel.pairs)
            print("M", *shape, method, duration, duration / 2)
    # The sign intervals assume independent signs around a common median. Bonferroni allows dependence across the 24 comparisons.
    rank = max(
        i
        for i in range(1, 17)
        if 24 * 2 * sum(comb(32, j) for j in range(i)) / 2**32 <= 0.05
    )
    require(rank == 7, "interval rank")
    print("ratio width budget lanes method first second lower median upper same pass")
    for shape, panels in sorted(groups.items()):
        for j, name in enumerate(("waves", "block")):
            ratios = [
                [Fraction(row[2 + j], row[1]) for row in panel.pairs]
                for panel in panels
            ]
            combined = sorted(ratios[0] + ratios[1])
            a, b = map(median, ratios)
            lower, upper = combined[rank - 1], combined[-rank]
            same = all(panel.same[j] for panel in panels)
            passed = same and max(a, b) < 1 and upper < Fraction(9, 10)
            summary = (a, b, lower, median(combined), upper)
            print(
                "R",
                *shape,
                name,
                *(f"{float(v):.12g}" for v in summary),
                int(same),
                int(passed),
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cells", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--samples", type=int, default=16, help="Policy replays per cell, zero for all"
    )
    args = parser.parse_args()
    require(args.samples >= 0, "negative sample count")
    entries = []
    cells = sys.stdin.read() if str(args.cells) == "-" else args.cells.read_text()
    for line in cells.splitlines():
        name, *rest = line.split()
        c = Cell(name, *map(int, rest))
        require(
            c.width in (4, 32)
            and c.budget in (32, 128)
            and c.lanes in (1, 64, 1024)
            and 0 <= c.seed <= MASK,
            name,
            "cell shape",
        )
        entries.append(c)
    require(
        entries and len({c.key for c in entries}) == len(entries),
        "missing or duplicate cells",
    )
    if not args.quick:
        shapes = set(product((4, 32), (32, 128), (1, 64, 1024)))
        require(
            len(entries) == 24
            and all({c.shape for c in entries[i : i + 12]} == shapes for i in (0, 12)),
            "two complete panels required",
        )
        for width in (4, 32):
            maps = [
                {c.seed for c in entries[i : i + 12] if c.width == width}
                for i in (0, 12)
            ]
            require(
                all(len(seeds) == 1 for seeds in maps) and maps[0] != maps[1],
                "map identity",
                width,
            )
        require(
            len({c.seed for c in entries}) == 4
            and all(c.seed not in (0, 817, 1974, MASK) for c in entries),
            "map reuse",
        )
        for i, c in enumerate(entries):
            require(
                c.key == "-".join(map(str, ("ab"[i // 12], *c.shape))),
                c.key,
                "panel order",
            )
    records = {}
    opener = gzip.open if args.log.suffix == ".gz" else open
    with opener(args.log, "rt", encoding="ascii") as log_file:
        for line in log_file:
            if line.startswith("wall=") and line.rstrip().endswith("status=0"):
                continue
            kind, key, *fields = line.split()
            require(
                kind
                in {
                    "cpu",
                    "fixed",
                    "model",
                    "root",
                    "layout",
                    "answer",
                    "check",
                    "clock",
                },
                key,
                kind,
            )
            records.setdefault(key, defaultdict(list))[kind].append(fields)
    require(set(records) == {c.key for c in entries}, "cell names")
    print("checked cell roots replayed max_abs_error")
    print(
        "coverage cell visited_actions optimal_covered excluded_ticks selection_ticks sink_edges max_depth depth_sum depth_counts..."
    )
    checked = {}
    for key, group in groupby(
        sorted(entries, key=lambda c: (c.width, c.seed)),
        key=lambda c: (c.width, c.seed),
    ):
        game = Game(*key)
        for c in group:
            checked[c.key] = verify(game, c, records[c.key], args.samples, args.quick)
    groups = defaultdict(list)
    for c in entries:
        groups[c.shape].append(checked[c.key])
    report(groups, args.quick)


if __name__ == "__main__":
    main()
