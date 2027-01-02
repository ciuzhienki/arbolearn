"""Four synthetic checks. Optional arguments are the CPU lane simulator and host."""

import math
import struct
import subprocess
import sys
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

N8, J64 = (8, 4, 0), (64, 6, 2)
ZERO = (0.5, 0.0, 0.0, 0.0, 0.0)
KEEP = (0.5, 0.0, 0.0, 1.0, 1.0)


def words(numbers):
    return struct.pack(f"<{len(numbers)}d", *numbers)


def wire(rows, terminal, price):
    data = []
    for (p, a, b, x, y), (q, c, d, z, w) in rows:
        data.extend([a, x, c - a, z - x, b - a, y - x, p, d - c, w - z, q])
    t, u = terminal
    return data, words([t, u - t, price])


def simulate(binary, rows, terminal, price, schedule):
    length, rounds, method = schedule
    h = len(rows)
    m = h // length
    data, tail = wire(rows, terminal, price)
    header = struct.pack("<6i", h, 1, rounds, 2, length, method)
    blocked = [v for i in range(10 * length) for v in data[i :: 10 * length]]
    raw = subprocess.check_output([binary], input=header + words(blocked) + tail)
    out = struct.unpack(f"<{6 * h + 3 * m}d", raw)
    table = [
        out[(6 * (t % length) + k) * m + t // length]
        for t in range(h)
        for k in range(6)
    ]
    return table, out[-m:]


def check_host(binary, rows, terminal, price, table, outside):
    data, tail = wire(rows, terminal, price)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        (path / "rows").write_bytes(words(data))
        (path / "tail").write_bytes(tail)
        (path / "mass").write_bytes(words([0.5]))
        (path / "table").write_bytes(words(table))
        inputs = [str(len(rows)), "1", path / "rows", path / "tail"]
        subprocess.run([binary, "solve", *inputs, "serial", path / "cpu"], check=True)
        check = subprocess.run(
            [binary, "verify", *inputs, path / "mass", path / "table"],
            check=False,
            text=True,
            capture_output=True,
        )
        cpu = struct.unpack(f"<{len(table)}d", (path / "cpu").read_bytes())
    if outside:
        assert check.returncode and "outside the forecast scoring range" in check.stderr
        return cpu, {}
    check.check_returncode()
    header, values = check.stdout.splitlines()
    return cpu, dict(zip(header.split(), values.split(), strict=True))


def double_rounding(tools):
    c, u, h = 2.0**23, 2.0**-29, 128
    assert math.ulp(c) == u
    assert (c + u / 2) + u / 2 == c and c + (u / 2 + u / 2) == c + u
    serial = c
    for _ in range(h):
        serial = (serial + u / 2) + 0.25 * (2 * u)
    assert (c + h * u) - serial == h * u > 1e-8
    if tools:
        left = (0.5, u / 2, u / 2, 0.25, 0.25)
        right = (0.5, 5 * u / 2, 5 * u / 2, 0.25, 0.25)
        case = ([(left, right)] * h, (c, c + 2 * u), 0.25)
        for schedule in (N8, J64):
            table, residual = simulate(tools[0], *case, schedule)
            cpu, _ = check_host(tools[1], *case, table, True)
            assert not any(residual)
            for t in range(h):
                v = c + (h - t) * u
                assert table[6 * t : 6 * t + 2] == [v, v + 2 * u]
                assert cpu[6 * t : 6 * t + 2] == (c, c + 2 * u)


def score_domain(tools):
    r, g = 2.0**24 - 1, 2.0**-24
    p = math.sqrt(0.75)
    serial = replay = 0.0
    for t in range(1, 18):
        serial = (serial + r) + g * p
        a, b = replay + r, replay + (r + g)
        replay = a + p * (b - a)
        assert replay - serial == (0 if t < 17 else g)
    if tools:
        row = (0.75, r, r + g, 0.0, 0.0)
        case = ([(row, row)] * 128, (0.0, 0.0), g)
        table, _ = simulate(tools[0], *case, N8)
        cpu, _ = check_host(tools[1], *case, table, True)
        assert cpu[-17 * 6] == serial


def lost_advantage(tools):
    # The price equals the local gap, so the action-one mass is sqrt(prior).
    u = 2.0**-60
    assert (-0.125 + u) + 0.125 == 0.0
    assert (Decimal("-0.125") + Decimal(u)) + Decimal("0.125") == Decimal(u)
    root = (0.5, 0.0, 0.0, 0.0, 1.0)
    for a, b, tiny, price, p, outside in (
        (-0.125, 0.125, u, 0.25, 0.25, False),
        (-(2.0**22), 2.0**-26, 2.0**-32, 2.0**-24, 0.75, True),
    ):
        g, lam = Decimal(b - a), Decimal(price)
        d = ((g - lam) ** 2 + 4 * g * lam * Decimal(p)).sqrt()
        gap = Decimal(a) + Decimal(tiny) + (d + g - lam) / 2
        prob = lam / ((gap**2 + lam**2).sqrt() + lam - gap)
        assert gap > 0 and (float(prob) - 0.5 > 1e-5) == outside
        center = (b - a) + price * (2 * p - 1)
        radius = 4 * price**2 * p * (1 - p)
        root64 = math.sqrt(float(Decimal(center) ** 2 + Decimal(radius)))
        assert (tiny + a) + (root64 + ((b - a) - price)) / 2 == 0.0
        if tools:
            right = (p, a, b, tiny, tiny)
            rows = [(root, root), (ZERO, right)] + [(ZERO, KEEP)] * 126
            case = (rows, (0.0, 1.0), price)
            for schedule in (N8, J64):
                table, residual = simulate(tools[0], *case, schedule)
                cpu, report = check_host(tools[1], *case, table, outside)
                assert not any(residual) and table[2:6] == [0.0, 0.0, 0.5, 0.5]
                assert cpu[2] > 0 and abs(cpu[4] - float(prob)) < 1e-14
                if not outside:
                    assert report["changed"] == "2" and report["strict"] == "0"
                    assert report["policy"] == "1"


def propagation(tools):
    price = 1 / 128
    for h in (128, 512, 2048):
        m = h // 64
        d = 8 * max(0, m - 7)
        ends = [16 * price * (m - j - 1) for j in range(m)]
        for _ in range(6):
            ends = [x + 32 * price for x in ends[1:]] + [0.0]
        assert ends[0] + 63 * price / 2 - price * ((h - 1) / 2 - d) == -price * d
        loss = price * (math.sqrt(1 + d * d) - 1)
        assert (loss > h / 10000) == (h > 128)
        if not tools:
            continue
        root = (0.5, 0.0, price * (d - (h - 1) / 2), 0.0, 1.0)
        right = (0.25, 0.0, price, 1.0, 1.0)
        case = ([(root, root)] + [(ZERO, right)] * (h - 1), (0.0, 0.0), price)
        for schedule in (N8, J64):
            table, residual = simulate(tools[0], *case, schedule)
            cpu, score = check_host(tools[1], *case, table, False)
            k = max(0, m - 7) if schedule == J64 else 0
            assert residual == (-16 * price,) * k + (0.0,) * (len(residual) - k)
            assert cpu[2] == d * price and table[2] == (-d if k else d) * price
            assert abs(float(score["root"]) + (loss if k else 0)) < 1e-14
            assert score["policy"] == str(int(k == 0))
            if schedule == J64 and h == 128:
                assert simulate(tools[0], *case, (64, 1, 2)) == (table, residual)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 3):
        raise SystemExit("Run without -O. Optional arguments are BLOCK_SIM HOST.")
    with localcontext() as context:
        context.prec = 100
        for test in (double_rounding, score_domain, lost_advantage, propagation):
            test(sys.argv[1:])
            print(test.__name__, "passed")
