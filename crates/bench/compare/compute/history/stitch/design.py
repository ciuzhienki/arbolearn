"""Reconstruct the simulator, empirical planner, independent labels, and fitted grid."""

import hashlib
import json
import math
import statistics as st
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANELS = {"development": 12, "screen": 20, "validation": 2, "a": 32, "b": 32}
STOPS = (48, 96)
HORIZON = {"recovery": 3, "relay": 6}
DISCOUNT = {"recovery": 0.95, "relay": 15 / 16}
RATES = (0.004, 0.016, 0.032)
TASKS = tuple(HORIZON)
DENSITY = ("dense", "sparse")
EPS = 1e-10


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def line(x):
    return (
        json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def opening(panel, seen):
    hashes = dict(ln.split() for ln in (HERE / "seeds.sha256").read_text().splitlines())
    path = HERE / f"{panel}.seeds"
    require(
        tuple(hashes) == tuple(PANELS) and digest(path) == hashes[panel], "commitment"
    )
    values = json.loads(path.read_bytes())
    require(set(values) == set(TASKS), "task index")
    for row in values.values():
        require(len(row) == 4 + (panel == "development"), "base count")
        for x in row:
            require(
                type(x) is int
                and 2**55 <= x < 2**61
                and not x % 4096
                and x not in seen,
                "seed range or reuse",
            )
            seen.add(x)
    return values


def grid(density):
    for rule in "DTJ":
        for h in (1, 7, 14, 28):
            if rule == "J" and density == "dense" and h > 1:
                continue
            for k in range(3):
                yield f"{rule}{h}-{k}"


def arms(density, chosen):
    for rule in "DTJ":
        for label in (rule, rule + "1"):
            yield label, chosen[label]
        h = 1 if rule == "J" and density == "dense" else 14
        for read in "LU":
            yield rule + read, f"{rule}{h}-1{read}"


def jobs(panel, bases, task, choices):
    for i in range(1, PANELS[panel] + 1):
        args = [*(str(seed + i) for seed in bases[:4]), task, panel, str(i)]
        for density in DENSITY:
            names = list(grid(density))
            if panel != "development":
                keep = {key[:-1] for _, key in arms(density, choices[density])}
                names = [n for n in names if n in keep]
                require(set(names) == keep, "fixed support")
            j = (i - 1) % len(names)
            args.append(",".join(names[j:] + names[:j]))
        yield args


def draw(seed, i):
    mask = 2**64 - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return ((z ^ (z >> 31)) >> 11) / 2**53


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def floats(data, n):
    require(len(data) == n, "dimension")
    xs = struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *data))
    require(all(map(math.isfinite, xs)), "nonfinite")
    return xs


def positions(args):
    anchors = (
        (0, 0.25, 0.75, 0.875, 1) if int(args[2]) % 2 else (0, 0.125, 0.25, 0.75, 1)
    )
    if args[5] == "screen":
        return anchors + tuple(i / 32 for i in range(9, 24, 2))
    if args[5] in ("a", "b"):
        return anchors + tuple(i / 64 for i in range(17, 48, 2))
    return anchors


def offers(task, xs):
    for x in xs:
        for t in range(HORIZON[task]):
            for c in range(2):
                for a in range(3):
                    if task == "recovery":
                        p = (
                            1
                            - (1 - (0.50 + 0.35 * c) / (1 + 2 * x * x))
                            * (1.0, 0.6, 0.36)[a]
                        )
                        yield p, -0.18 * a, 1.0
                    else:
                        p = (
                            0.05
                            + 0.78 * c
                            + (0.08 + 0.20 * x) * (1 - 0.75 * c) * (0, 1, 1.5)[a]
                        )
                        yield p, -(0, 0.055, 0.127)[a], float(t == 5)


def table(task, xs, seed=None, outcomes=None, count=None):
    result = []
    for i, (p, base, bonus) in enumerate(offers(task, xs)):
        if seed is not None:
            p = sum(draw(seed, 96 * i + j) < p for j in range(96)) / 96
        elif outcomes is not None:
            require(count in STOPS, "training prefix")
            stride = HORIZON[task] * 6 * len(xs) * 3
            p = (
                sum(
                    outcomes[k * stride + 3 * i + j] == "1"
                    for k in range(count // 3)
                    for j in range(3)
                )
                / count
            )
        result.append((base + bonus * p, p))
    return result


def interpolate(xs, laws, extra):
    out = list(laws)
    width = len(laws) // len(xs)
    for x in extra:
        r = next(i for i, y in enumerate(xs) if x < y)
        weight = (x - xs[r - 1]) / (xs[r] - xs[r - 1])
        for k in range(width):
            out.append(
                tuple(
                    a + weight * (b - a)
                    for a, b in zip(
                        laws[(r - 1) * width + k], laws[r * width + k], strict=True
                    )
                )
            )
    return out


def solve(task, laws, policy=None):
    span = 2 * HORIZON[task]
    gamma = DISCOUNT[task]
    v = [0.0] * (len(laws) // 3)
    q = [0.0] * len(laws)
    for i in reversed(range(len(v))):
        child = 2 * (i // 2 + 1)
        for k in range(3 * i, 3 * i + 3):
            reward, p = laws[k]
            q[k] = (
                reward
                if i % span >= span - 2
                else reward + gamma * ((1 - p) * v[child] + p * v[child + 1])
            )
        v[i] = max(q[3 * i : 3 * i + 3]) if policy is None else q[3 * i + policy[i]]
    return v, q


def greedy(pred):
    return tuple(
        max(range(3), key=pred[i : i + 3].__getitem__) for i in range(0, len(pred), 3)
    )


def forward(task, laws, policy):
    span = 2 * HORIZON[task]
    mass = [1.0] * len(policy)
    total = []
    for i, a in enumerate(policy):
        reward, p = laws[3 * i + a]
        total.append(mass[i] * reward)
        if i % span < span - 2:
            child = 2 * (i // 2 + 1)
            w = DISCOUNT[task] * mass[i]
            mass[child] += w * (1 - p)
            mass[child + 1] += w * p
    return st.fmean(total)


def metrics(task, laws, best, pred):
    optimum, q = best
    policy = greedy(pred)
    v, _ = solve(task, laws, policy)
    ret = st.fmean(v)
    require(abs(ret - forward(task, laws, policy)) < 1e-12, "return")
    regret = []
    agree = []
    err = []
    for i, a in enumerate(policy):
        u = q[3 * i : 3 * i + 3]
        z = pred[3 * i : 3 * i + 3]
        regret.append(max(u) - u[a])
        for j, k in ((0, 1), (0, 2), (1, 2)):
            if abs(u[j] - u[k]) > EPS:
                agree.append(
                    0.5 if z[j] == z[k] else int((u[j] - u[k]) * (z[j] - z[k]) > 0)
                )
        ua, ub, _ = sorted(u, reverse=True)
        za, zb, _ = sorted(z, reverse=True)
        err.append(abs((ua - ub) - (za - zb)))
    gap = st.fmean(optimum) - ret
    require(gap >= -EPS, "oracle")
    first = [x for i, x in enumerate(v) if i % (2 * HORIZON[task]) < 2]
    return (
        ret,
        st.fmean(first),
        st.fmean(regret),
        st.fmean(d <= EPS for d in regret),
        st.fmean(agree),
        st.fmean(err),
        gap,
        int(gap >= 0.025),
    )
