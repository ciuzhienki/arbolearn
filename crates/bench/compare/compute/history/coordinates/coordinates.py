"""Independent replay, integer-unit oracles, and policy evaluation."""

import hashlib
import math
import statistics as st
import struct
from fractions import Fraction

TASKS = ("recovery", "throughput")
PANELS = {"development": 12, "validation": 2, "a": 16, "b": 16}
UNITS = {"O": (1, 0), "P": (100, 0), "R": (1, -1), "E": (8, 0)}
ARMS = tuple(method + unit for method in "ABCD" for unit in UNITS)
GAMMA = {"recovery": 0.75, "throughput": 0.875}
STOPS = (96, 192)
RATES = ("0.001", "0.004", "0.016")
CANDIDATES = tuple((i, j) for i in range(3) for j in range(2))
HIDDEN = tuple(x / 64 for x in range(17, 49, 2))
EPS = 1e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def draw(seed, i):
    mask = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return ((z ^ (z >> 31)) >> 11) / 2**53


def anchors(layout):
    return (0, 0.25, 0.75, 0.875, 1) if layout % 2 else (0, 0.125, 0.25, 0.75, 1)


def offers(task, xs):
    for x in xs:
        for stage in range(3):
            for s in range(2):
                for a in range(3):
                    if task == "recovery":
                        p = (
                            1
                            - (1 - (0.50 + 0.35 * s) / (1 + 2 * x * x))
                            * (1.0, 0.6, 0.36)[a]
                        )
                        good = 100 - 18 * a
                        cost = 100
                    else:
                        p = (0.60 + 0.30 * s) / (1 + x) ** a
                        good = (0, 16, 26)[a] + 20 * s
                        cost = (stage + 1) * 25
                    yield p, good, cost


def replay(args, tape):
    seed, _, layout, phase = map(int, args[:4])
    task = args[4]
    order, outcomes, proof = tape
    require(order == [int(3 * draw(phase, i)) for i in range(30)], "first action")
    require(len(outcomes) == 192 and len(proof) == 16, "tape shape")
    laws = list(offers(task, anchors(layout)))
    history = []
    for t, bits in enumerate(outcomes):
        require(type(bits) is int and 0 <= bits < 2**30, "outcome range")
        for i, start in enumerate(order):
            k = 3 * i + (start + t) % 3
            p, good, cost = laws[k]
            y = draw(seed, t * 90 + k) < p
            require((bits >> i) & 1 == y, "outcome")
            u = 1 if i % 6 >= 4 else 1 - GAMMA[task]
            history.append((8 * (good - cost * (1 - y)), int(8 * u)))
    return check_maps(history, proof)


def coordinates(prefix, method, unit):
    """Independent exact projection in monetary units. Return z = alpha*R + beta*U."""
    a, c = UNITS[unit]
    rz = [
        (Fraction(a * r, 800) + Fraction(c * u, 8), Fraction(u, 8), n)
        for (r, u), n in prefix.items()
    ]
    b = 0
    if method == "A":
        s = 1
    elif method == "B":
        s = max(abs(r) for r, _, _ in rz)
    else:
        v = sum(n * u * u for _, u, n in rz)
        require(v > 0, "unidentified origin")
        b = sum(n * r * u for r, u, n in rz) / v
        s = max(abs(r - u * b) for r, u, _ in rz)
        if s > 0 and method == "D":
            exponent = s.numerator.bit_length() - s.denominator.bit_length()
            rounded = Fraction(2) ** exponent
            s = rounded * (1 + (rounded < s))
    require(s > 0, "unidentified unit")
    return Fraction(a, 800) / s, Fraction(c - b, 8) / s


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def floats(word, n):
    require(len(word) == n, "width")
    xs = struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *word))
    require(all(map(math.isfinite, xs)), "nonfinite")
    return xs


def check_maps(history, proof):
    from collections import Counter

    prefix = Counter(history[:720])
    after = Counter(history[720:])
    levels = sorted(prefix.keys() | after.keys())
    # Repeated levels carry multiplicity in the return-origin projection.
    keys = []
    counts = []
    for arm, (coeff, evidence) in zip(ARMS, proof, strict=True):
        x, y = coordinates(prefix, *arm)
        den = math.lcm(x.denominator, y.denominator)
        key = [int(x * den), int(y * den), den]
        require(coeff == key, "normalization")
        inputs = [[r, u, bits(float(x * r + y * u))] for r, u in levels]
        require(inputs == evidence, "reward bits")
        peak = max(abs(x * r + y * u) for r, u in prefix)
        counts.append(
            sum(n for (r, u), n in after.items() if abs(x * r + y * u) > peak)
        )
        keys.append(key)
    for indexes in ((4, 5, 7), (8, 9, 10, 11), (12, 14, 15)):
        require(all(proof[i] == proof[indexes[0]] for i in indexes), "invariance")
    return keys, counts


def table(task, xs, seed=None):
    laws = []
    for k, (p, good, cost) in enumerate(offers(task, xs)):
        if seed is not None:
            p = sum(draw(seed, k * 96 + j) < p for j in range(96)) / 96
        laws.append(((good - cost * (1 - p)) / 100, p))
    return laws


def backward(laws, gamma, policy=None):
    values = [0.0] * (len(laws) // 3)
    q = [0.0] * len(laws)
    for i in reversed(range(len(values))):
        for k in range(i * 3, i * 3 + 3):
            r, p = laws[k]
            j = i - i % 2 + 2
            q[k] = (
                r
                if i % 6 >= 4
                else r + gamma * ((1 - p) * values[j] + p * values[j + 1])
            )
        values[i] = (
            max(q[i * 3 : i * 3 + 3]) if policy is None else q[i * 3 + policy[i]]
        )
    return values, q


def forward(laws, gamma, policy):
    """Propagate discounted visitation mass from all starts."""
    mass = [1.0] * len(policy)
    gains = []
    for i, a in enumerate(policy):
        r, p = laws[i * 3 + a]
        gains.append(mass[i] * r)
        if i % 6 < 4:
            j = i - i % 2 + 2
            mass[j] += gamma * (1 - p) * mass[i]
            mass[j + 1] += gamma * p * mass[i]
    return math.fsum(gains) / len(mass)


def greedy(pred):
    return tuple(
        max(range(3), key=pred[i : i + 3].__getitem__) for i in range(0, len(pred), 3)
    )


def gap(row):
    hi, second, _ = sorted(row, reverse=True)
    return hi - second


def metrics(laws, gamma, best, q, pred, key):
    choices = greedy(pred)
    values, _ = backward(laws, gamma, choices)
    mean = st.fmean(values)
    require(abs(mean - forward(laws, gamma, choices)) < 1e-12, "return")
    regrets = []
    errors = []
    pair = []
    gain = key[2] / (800 * key[0])
    for i, a in enumerate(choices):
        target = q[3 * i : 3 * i + 3]
        actual = pred[3 * i : 3 * i + 3]
        regrets.append(max(target) - target[a])
        errors.append(abs(gap(target) - gain * gap(actual)))
        for l, r in ((0, 1), (0, 2), (1, 2)):
            z = target[l] - target[r]
            if abs(z) > EPS:
                delta = actual[l] - actual[r]
                pair.append(0.5 if not delta else int(delta * z > 0))
    return (
        mean,
        st.fmean(values[::6] + values[1::6]),
        st.fmean(regrets),
        st.fmean(x <= EPS for x in regrets),
        st.fmean(pair),
        st.fmean(errors),
        int(best - mean >= 0.025),
    )
