"""Independent Decimal bisection, absolute two-state induction, no timings."""

import itertools
import math
import subprocess
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def synthetic(h, kind):
    # Synthetic stress cases only. No experimental data or sampling.
    def state(t, s):
        p = (1 + (71 * t + 37 * s + 13) % 255) / 256
        penalty = 2.0 ** (-(5 * t + 3 * s + 1) % 14 - 12)
        r0 = ((19 * t + 41 * s + 7) % 61 - 30) / 64
        r1 = ((29 * t + 31 * s + 11) % 59 - 29) / 64
        if kind == "mix":
            a = ((19 * t + s) % 41) / 40
            b = ((37 * t + 19 * s) % 61) / 60
        else:
            base = s if kind == "stay" else 1 - s
            a = abs(base - (t % 3) / 8192)
            b = abs(base - ((t + s) % 5 + 1) / 8192)
        if (t + 5 * s) % 43 == 11:
            r1, b = r0, a
        return (p, penalty, r0, r1, a, b)

    return ((0.25, 1.5), [(state(t, 0), state(t, 1)) for t in range(h)])


def cases():
    for h in (1, 3, 31, 32, 128, 512, 2048):
        yield f"mix-{h}", synthetic(h, "mix")
    for kind in ("stay", "flip"):
        yield f"{kind}-2048", synthetic(2048, kind)
    q = (0.5, 1.0, 0.0, 0.0, 0.0, 1.0)
    zero = (0.5, 1.0, 0.0, 0.0, 0.0, 0.0)
    tiny = (0.5, 1.0, 0.0, 2.0**-65, 0.0, 0.0)
    yield "tiny", ((0.0, 0.0), [(q, q), (zero, tiny)])
    yield "shift", ((2.0**58,) * 2, [(q, q), (zero, (0.25, 0.5, 1.0, 1.0, 0.0, 0.0))])
    # A rounded reward difference can turn a strict decision into a tie.
    epsilon = 2.0**-60
    lost = (0.5, 1.0, 1.0, epsilon, 0.0, 1.0)
    yield "cancel-gap", ((0.0, 1.0), [(lost, zero)])
    a = (0.5, 0.75, -0.75, 0.25, 0.0, 0.0)
    b = (0.5, 1.0, epsilon, epsilon, 0.0, 0.0)
    yield "cancel-state", ((1.0, 1.0), [(q, q), (a, b)])
    limit = 2.0**24
    a = (0.5, 1.0, -limit, -limit, 0.0, 0.0)
    b = (0.5, 1.0, 2.0**-30, 2.0**-30, 0.0, 0.0)
    yield "cancel-base", ((limit, limit), [(a, a), (b, b)])
    large = 2.0**60
    a = (0.5, 1.0, -large, -large, 0.0, 0.0)
    b = (0.5, 1.0, 1.0, 1.0, 0.0, 0.0)
    yield "common-shift", ((large, large), [(a, a), (b, b)])
    a = (0.5, 1.0, 1.0, 1.0, 0.5, 0.5)
    yield "extreme-offset", ((-1e300, 1e300), [(a, a)])
    for i, pair in enumerate(
        [
            ((1e-300, 1e200, 0.0, 1e200), (0.5, 1e-300, -1e300, 0.0)),
            ((0.5, 1e-300, 0.0, -1e300), (0.5, 1e300, 0.0, 1e-100)),
            ((2.0**-1074, 1.0, 0.0, 1.0), (0.25, 2.0**-1074, -1.0, 0.0)),
            ((0.3, 1e300, -1e-100, 0.0), (0.9999999999999999, 1e-250, -1.0, 0.0)),
        ]
    ):
        yield f"extreme-{i}", ((0.0, 0.0), [tuple((*z, 0.0, 0.0) for z in pair)])


def reference(problem, extreme):
    terminal, pairs = problem
    with localcontext() as ctx:
        ctx.prec = 760 if extreme else 86
        depth = 2200 if extreme else 140
        previous = tuple(map(Decimal.from_float, terminal))
        result = []
        for pair in reversed(pairs):
            resolved = []
            for data in pair:
                p, price, r0, r1, a, b = map(Decimal.from_float, data)
                v, w = previous
                q0 = r0 + (1 - a) * v + a * w
                q1 = r1 + (1 - b) * v + b * w
                gap = q1 - q0
                if not gap:
                    prob = p
                else:
                    lo, hi = Decimal(0), Decimal(1)
                    # Positive denominator cleared in the first-order equation.
                    for _ in range(depth):
                        prob = (lo + hi) / 2
                        residual = gap * prob * (1 - prob) + price * (p - prob)
                        if residual > 0:
                            lo = prob
                        elif residual < 0:
                            hi = prob
                        else:
                            break
                value = (1 - prob) * q0 + prob * q1
                resolved.append((prob, value, gap, int(gap > 0)))
            result.append(resolved)
            previous = tuple(x[1] for x in resolved)
        return [(*map(float, r[:3]), r[3]) for pair in reversed(result) for r in pair]


def encode(problem):
    terminal, pairs = problem
    return " ".join(
        map(
            str,
            itertools.chain(
                (len(pairs),), terminal, *(row for pair in pairs for row in pair)
            ),
        )
    )


def check(worker):
    data = list(cases())
    proc = subprocess.run(
        [worker],
        input="\n".join(encode(p) for _, p in data),
        text=True,
        check=True,
        capture_output=True,
    )
    lines = iter(proc.stdout.splitlines())
    worst = [[0.0] * 3 for _ in range(2)]
    checked = 0
    modes = set()
    for name, problem in data:
        mode = next(lines)
        modes.add(mode)
        extreme = name.startswith("extreme-")
        truth = reference(problem, extreme)
        for i, row in enumerate(truth):
            for j in range(2):
                *values, decision = map(float, next(lines).split())
                if decision != row[3]:
                    raise ValueError((name, i, j, "greedy", decision, row[3]))
                if not 0 <= values[0] <= 1:
                    raise ValueError("posterior range")
                for k, (est, target) in enumerate(zip(values, row[:3], strict=True)):
                    delta = abs(est - target)
                    if not math.isfinite(delta):
                        raise ValueError("nonfinite")
                    if extreme:
                        if delta > max(8 * math.ulp(target), 4e-14 * abs(target)):
                            raise ValueError((name, i, j, k, est, target))
                    elif delta > 5e-10:
                        raise ValueError((name, i, j, k, est, target))
                    if not extreme:
                        worst[j][k] = max(worst[j][k], delta)
        checked += len(truth)
    if modes != {"Prepared", "Scaled", "RepeatedScaled"}:
        raise ValueError(("dispatch coverage", modes))
    if list(lines):
        raise ValueError("trailing rows")
    print("checked rows", checked, "ordinary maxima selected/scaled", worst)


if __name__ == "__main__":
    flags = [
        "rustc",
        "--edition=2024",
        "-Dwarnings",
        "-Copt-level=3",
        "-Ccodegen-units=1",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        unit = Path(tmp) / "tests"
        worker = Path(tmp) / "driver"
        subprocess.run([*flags, "--test", ROOT / "serial.rs", "-o", unit], check=True)
        subprocess.run([unit, "--test-threads=1"], check=True)
        subprocess.run([*flags, ROOT / "driver.rs", "-o", worker], check=True)
        check(worker)
