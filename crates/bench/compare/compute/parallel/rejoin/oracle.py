"""Reconstruct the sampled schedules and every native trajectory independently."""

import struct

from record import require

MASK = (1 << 64) - 1
MAP = "SFFFFHFHFFFHHFFG"
LIMIT = (200, 100)
START = (36, 0)
GOAL = (47, 15)
# Convert the source's binary64 probabilities to exact integer masses.
P = 1.0 / 3.0
CENTER = int(P * 2**54)
SIDE = int((1.0 - P) * 2**53)
TOTAL = 2 * SIDE + CENTER


def bits(x):
    return int.from_bytes(struct.pack(">d", x), "big")


def mix(x):
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def rotate(x, k):
    return ((x << k) | (x >> (64 - k))) & MASK


class Stream:
    def __init__(self, seed):
        self.state = tuple(
            mix((seed + i * 0x9E3779B97F4A7C15) & MASK) for i in range(1, 5)
        )

    def word(self):
        a, b, c, d = self.state
        self.state = (
            a ^ b ^ d,
            b ^ c ^ a,
            c ^ a ^ ((b << 17) & MASK),
            rotate(d ^ b, 45),
        )
        return (rotate((a + d) & MASK, 23) + a) & MASK

    def index(self, n):
        while True:
            x = self.word() * n
            if x & MASK >= (1 << 64) % n:
                return x >> 64

    def shuffle(self, items):
        for n in range(len(items), 1, -1):
            j = self.index(n)
            items[n - 1], items[j] = items[j], items[n - 1]

    def offset(self):
        prefix = self.word()
        width = 64
        while True:
            low = prefix * TOTAL
            high = low + TOTAL
            left = SIDE << width
            right = (SIDE + CENTER) << width
            if high <= left:
                return -1
            if low >= right:
                return 1
            if low >= left and high <= right:
                return 0
            prefix = (prefix << 64) + self.word()
            width += 64


def transition(task, cell, arm, stream):
    direction = (arm + stream.offset()) % 4
    n = (12, 4)[task]
    row, col = divmod(cell, n)
    # Cliff orders north, east, south, west. Lake starts west and moves counterclockwise.
    dr, dc = ((-1, 0), (0, 1), (1, 0), (0, -1))[3 - direction if task else direction]
    row = max(0, min(3, row + dr))
    col = max(0, min(n - 1, col + dc))
    point = n * row + col
    if task:
        return point, int(MAP[point] == "G"), MAP[point] in "HG", MAP[point] == "H"
    if 37 <= point <= 46:
        return 36, -100, False, True
    return point, -1, point == 47, False


def start(task, moves, world):
    choose = Stream(moves)
    rng = Stream(world)
    cell = START[task]
    n = choose.index(32)
    for _ in range(n):
        cell, _, done, _ = transition(task, cell, choose.index(4), rng)
        if done:
            cell = START[task]
    return [cell, n]


def trajectory(task, cell, policy, arm, index, seed, touched):
    rng = Stream(seed)
    score = starts = 0
    failures = [0] * 4
    for t in range(LIMIT[task]):
        action = arm if t == 0 else policy[cell]
        touched.add((t, cell, action, rng.state))
        cell, reward, done, fail = transition(task, cell, action, rng)
        score += reward
        starts += cell == START[task]
        if fail:
            failures[t // 64] |= 1 << (t % 64)
        if done:
            break
    return [
        arm,
        index,
        seed,
        score,
        starts,
        cell,
        t + 1,
        int(done),
        *failures,
        *rng.state,
    ]


def score_bits(rows, finalists, ranked):
    slots = sorted(finalists)
    counts = [len(row) for row in rows]
    common = min(counts[i] for i in slots)
    paired = {i: sum(rows[i][:common]) / common for i in slots}
    answer = [max(slots, key=paired.get), int(ranked), *slots]
    for keep, correct in [(range(4), False), (slots, False), (slots, True)]:
        answer.extend((4, 1))
        visits = sum(counts[i] for i in keep)
        for i in keep:
            mean = paired[i] if correct else sum(rows[i]) / counts[i]
            answer.extend([i, counts[i], bits(mean), bits(counts[i] / visits)])
    return answer


def reconstruct(task, cell, policy, budget, seed):
    """Count one physical step per exact key, independently of representative links."""
    stream = Stream(seed)
    key = Stream(stream.word()).word() if budget else None
    output = []
    rows = [[] for _ in range(4)]
    calls = [0, 0]
    merged = [0, 0]
    seen = set()

    def draw(phase, index, slots):
        touched = set()
        for arm in slots:
            trial = mix(key ^ index) if budget else stream.word()
            if not budget:
                require(trial not in seen, "control seed collision")
                seen.add(trial)
            trace = trajectory(task, cell, policy, arm, index, trial, touched)
            rows[arm].append(trace[3])
            calls[phase] += trace[6]
            output.append(trace)
        merged[phase] += len(touched)

    width = budget // 8 if budget else 8
    for index in range(width):
        draw(0, index, range(4))
    scores = []
    if budget:
        ties = Stream(mix(seed ^ 0x0A36AF23B0A5111B))
        order = list(range(4))
        ties.shuffle(order)
        values = [sum(row) for row in rows]
        ranked = min(values) != max(values)
        order.sort(key=lambda x: -values[x])
        survivors = order[:2]
        ties.shuffle(survivors)
        n, extra = divmod(budget - 4 * width, 2)
        for index in range(width, width + n):
            draw(1, index, survivors)
        if extra:
            draw(1, width + n, survivors[:extra])
        scores = score_bits(rows, survivors, ranked)
    else:
        require(calls == merged, "independent collision")
    return [[calls, calls, merged], scores, output]
