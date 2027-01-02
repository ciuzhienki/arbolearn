"""Read complete CPU/GPU comparisons. Missing rows and malformed inputs fail closed."""

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from jobs import MODES, ROUNDS, cold, lines, requests, require, unusual, verify_inputs


@dataclass
class Case:
    name: str
    panel: str
    family: int
    lanes: int
    steps: int
    planes: int
    signal: str
    gamma: float
    lam: float
    precision: int
    work: tuple
    checksum: str
    pairs: dict
    serial: list

    def ratio(self, mode, first=None):
        values = [y / x for order, x, y in self.pairs[mode] if first in (None, order)]
        require(len(values) > 0, "empty comparison")
        return median(values)

    @property
    def gap(self):
        return max(s[2] for s in self.serial)


def row(stream, prefix, n):
    line = next(stream, "")
    require(line.endswith("\n"), f"missing or incomplete {prefix} row")
    fields = line[:-1].split("\t")
    require(
        len(fields) == n and fields[: len(prefix)] == prefix,
        f"expected {prefix}, found {fields[:4]}",
    )
    return fields[len(prefix) :]


def layout(b, t, g, lam, precise):
    h = 64
    while (g * lam) ** h >= (1e-37 if precise else 1e-19):
        h *= 2
    require(h <= t // 4 and b <= 128 and t >= 1024, "serial-only shape")
    enough = 1 << (((b * t + 2047) // 2048) - 1).bit_length()
    w = h if precise else min(h, max(64, h // 4, enough))
    return w, h, (1 + precise) * b * ((t + w - 1) // w)


def work_check(c):
    w, h, slots, failed, d, m, low, replay, whole, union, packed = c.work
    b, t = c.lanes, c.steps
    require(
        (w, h, slots) == layout(b, t, c.gamma, c.lam, c.precision),
        f"unexpected plan {c.name}",
    )
    # The horizon covers the final tile. All other tiles are full.
    require(
        0 <= failed <= b
        and 0 <= low <= c.precision * d
        and failed <= min(d, m)
        and max(d, m) * w <= replay <= (d + m) * w
        and replay <= failed * (t - 1)
        and replay % w == 0
        and min(packed, union) >= 0
        and (failed == 0) == (replay == 0)
        and all(x % w == 0 for x in (union, packed))
        and max((replay + 31) // 32, (whole // t) * w) <= packed <= union
        and union <= min(replay, whole)
        and whole % t == 0
        and (failed + 31) // 32 <= whole // t <= min((b + 31) // 32, failed),
        f"invalid replay counts {c.name}",
    )
    require(re.fullmatch("[0-9a-f]{16}", c.checksum), "invalid result diagnostic")


def parse(stream, spec, rounds):
    ident, _, b, t, p, signal, g, lam, precision, first = spec
    data = row(stream, ["work", ident], 14)
    case = Case(
        ident,
        ident[0],
        int(ident[1]),
        b,
        t,
        p,
        signal,
        float(g),
        float(lam),
        precision,
        tuple(map(int, data[:-1])),
        data[-1],
        defaultdict(list),
        [],
    )
    work_check(case)
    for r in range(1, 4):
        gpu, cpu, error = row(stream, ["serial", ident, str(r)], 6)
        times = int(gpu), int(cpu)
        gap = float(error)
        require(min(times) > 0 and 0 <= gap < 1e-10, f"control failure {ident}")
        case.serial.append((*times, gap))
    require(len({s[2] for s in case.serial}) == 1, "serial disagreement")
    for r in range(1, rounds + 1):
        for j in range(3):
            mode = MODES[(r + j) % 3]
            order = (first + r + j) % 2
            ns = row(stream, ["pair", ident, str(r), str(j), mode, str(order)], 8)
            x, y = map(int, ns)
            require(min(x, y) > 0, f"invalid time {ident}")
            case.pairs[mode].append((order, x, y))
    return case


def panel(path, specs, rounds):
    with path.open() as stream:
        result = [parse(stream, s, rounds) for s in specs]
        require(not stream.read(1), f"extra records in {path.name}")
    return result


def read_cold(path, specs):
    samples = defaultdict(lambda: [[], []])
    with path.open() as stream:
        for spec in cold(specs):
            ident, *_, first = spec
            fields = row(stream, ["cold", ident, str(first)], 5)
            times = tuple(map(int, fields))
            require(min(times) > 0, f"invalid cold time {ident}")
            samples[ident][first].append(times)
        require(not stream.read(1), "extra cold records")
    return samples


def read(records: Path):
    specs = requests(verify_inputs())
    require((records / "cases.tsv").read_text() == lines(specs), "wrong test cases")
    starts = read_cold(records / "cold.tsv", specs)
    cases = panel(records / "main.tsv", specs, ROUNDS)
    extra = unusual(specs, (records / "main.tsv").read_text())
    follow = records / "diagnostic.tsv"
    require(bool(extra) == follow.exists(), "wrong diagnostic coverage")
    repeated = panel(follow, extra, 2 * ROUNDS) if extra else []
    lookup = {c.name: c for c in cases}
    for c in repeated:
        base = lookup[c.name]
        require(
            (c.checksum, c.work, c.gap) == (base.checksum, base.work, base.gap),
            "repeat changed the answer or work",
        )
    return cases, starts, repeated
