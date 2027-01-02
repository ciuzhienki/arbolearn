"""Complete skills with explicit exogenous noise and a controller that sees only releases."""

from typing import NamedTuple

Q = 2400
METHODS = ("IID", "Latin", "Common", "Joint")
BUDGETS = (8, 16)


class Profile(NamedTuple):
    ticks: int
    fee: int
    dev: tuple[int, ...]
    valid: tuple[int, ...]
    test: tuple[int, ...]


LATE = Profile(6, 8, (72, 250), (104, 216), (60, 128, 174, 312))
CASES = {
    "Rare": Profile(2, 2, (10, 96), (18, 82), (6, 24, 72, 108)),
    "Gate": Profile(2, 13, (528, 1200), (576, 1128), (480, 600, 960, 1248)),
    "Late": LATE,
    "Mirror": LATE,
    "Trail": Profile(16, 10, (5, 14), (6, 12), (3, 7, 10, 18)),
    "Cross": Profile(2, 20, (120, 840), (240, 960), (60, 180, 540, 1200)),
}


def windows(name, q):
    """Supply the evaluator with two intervals per tick in units of 1/Q."""
    ticks = CASES[name].ticks
    for t in range(ticks):
        l, a, b = 600, 0, 0
        if name == "Cross":
            l, b = 0, q
        elif name == "Trail":
            w = 1 + min(t, ticks - t - 1)
            l, a, b = 120 * (t + 1), 4 * w, q * w
        elif name in ("Late", "Mirror") and t >= ticks - 2:
            a, b = 48, q
        elif t == ticks - 1:
            a, b = (480 if name == "Gate" else 0), q
        flip = name == "Mirror" or (name == "Trail" and t % 2)
        r = Q - l - b if flip else l
        yield (l, l + a), (r, r + b)


def simulator(name, q):
    """Evaluate at midpoints. Each open cell produces the same sign throughout."""
    coordinates = tuple(windows(name, q))

    def release(skill, noise):
        state = -1
        for pair, i in zip(coordinates, noise, strict=True):
            if not 0 <= i < Q:
                raise ValueError("coordinate outside the simulator")
            u = 2 * i + 1
            l, r = pair[skill]
            if name == "Cross":
                state *= u - 2 * r
            else:
                state = max(state, min(u - 2 * l, 2 * r - u))
        return int(state > 0)

    return release


def design(rng, n, ticks, latin):
    """Generate one coordinate at a time. The jitter is uniform over equivalent cells."""
    width = Q // n if latin else Q
    if latin and Q % n:
        raise ValueError("stratum cuts a cell")
    paths = [[] for _ in range(n)]
    for _ in range(ticks):
        order = list(range(n)) if latin else [0] * n
        if latin:
            rng.shuffle(order)
        for row, k in zip(paths, order, strict=True):
            row.append(k * width + rng.randrange(width))
    return paths


def choose(fee, g, d, a, b):
    """Return 0 for Guard and 1 for Dash given counts and falls in each arm."""
    return int(100 * (b * g - a * d) <= fee * g * d)


def play(name, method, g, d, release, rng):
    """Buy every scheduled rollout, choose once, then start an independent mission."""
    if method not in METHODS or min(g, d) < 1 or (method == "Joint" and g != d):
        raise ValueError("invalid sampling design")
    ticks, fee = CASES[name][:2]
    if method in ("Common", "Joint"):
        rows = design(rng, max(g, d), ticks, method == "Joint")
        left, right = rows[:g], rows[:d]
    else:
        left = design(rng, g, ticks, method == "Latin")
        right = design(rng, d, ticks, method == "Latin")
    a = sum(release(0, path) for path in left)
    b = sum(release(1, path) for path in right)
    skill = choose(fee, g, d, a, b)
    fall = release(skill, design(rng, 1, ticks, False)[0])
    return skill, fall, -ticks - fee * (skill == 0) - 100 * fall
