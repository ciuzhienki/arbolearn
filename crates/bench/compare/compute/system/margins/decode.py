"""Validate the order, grouping, words, masks, and nested costs of a panel."""

import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from run import groups

TASKS = {
    "lake": [4] * 11,
    "cliff": [4] * 37,
    "inventory": [5] * 9 + [4, 3, 2, 1],
    "control": [2, 2],
}


def require(test, message):
    if not test:
        raise ValueError(message)


def words(raw, size):
    require(len(raw) == 8 * size and re.fullmatch("[0-9a-f]+", raw), "binary32 words")
    values = struct.unpack(f">{size}f", bytes.fromhex(raw))
    require(all(map(math.isfinite, values)), "invalid float")
    return values


def positive(text):
    require(re.fullmatch("[1-9][0-9]{0,19}", text), "invalid clock")
    return int(text)


def fetch(lines, tag, *prefix):
    fields = next(lines, "").split(" ")
    expected = [tag, *map(str, prefix)]
    require(fields[: len(expected)] == expected, f"expected {tag} {prefix}")
    return fields[len(expected) :]


@dataclass
class Case:
    seed: str
    task: str
    panel: str
    offset: int
    replay: str
    start: str
    menus: list
    batches: list
    scores: list
    times: list
    final: str
    costs: tuple

    def matched(self, other):
        for key in ("seed", "task", "panel", "offset", "replay", "start", "menus"):
            require(getattr(self, key) == getattr(other, key), f"different {key}")
        require(
            [row[0] for row in self.batches] == [row[0] for row in other.batches],
            "different continuation masks",
        )


def batch(fields, task):
    loss, live, full, split, *padded = fields
    require(words(loss, 1)[0] >= 0, "negative loss")
    mask = int(live)
    require(0 <= mask < 16 and str(mask) == live, "bad mask")
    if task == "control":
        require(mask == 2, "control exposure")
    elif task == "inventory":
        require(mask == 15, "inventory exposure")
    words(full, 4)
    words(split, 4)
    require(len(padded) == int(mask.bit_count() == 1), "wrong padding")
    for item in padded:
        words(item, 1)
    for i in range(4):
        if not mask & (1 << i):
            k = slice(8 * i, 8 * i + 8)
            require(full[k] == split[k], "changed terminal")
    return mask, full, split, padded, loss


def case(lines, panel, seed, offset, task):
    require(not fetch(lines, "S", seed, task), "case header")
    replay, start = fetch(lines, "D")
    menus = []
    for index, width in enumerate(TASKS[task]):
        (menu,) = fetch(lines, "M")
        if task == "control":
            require(menu == ("10", "20")[index], "control menu")
        else:
            require(sorted(menu) == list("01234"[:width]), "invalid legal menu")
        menus.append(menu)
    batches = []
    scores = []
    for step in range(1, 65):
        batches.append(batch(fetch(lines, "B", step), task))
        if step % 8:
            continue
        for i, menu in enumerate(menus):
            (raw,) = fetch(lines, "Q", step, i)
            width = len(menu)
            words(raw, 4 * width)
            scores.append((step, i, raw))
    times = []
    block = 0
    for calls in (32, 256):
        values = [0] * 4
        for position in range(4):
            arm = (offset + position) % 4
            (nanos,) = fetch(lines, "T", calls, arm)
            values[arm] = positive(nanos)
        block += sum(values)
        if calls == 256:
            times = values
    (final,) = fetch(lines, "F")
    for digest in (replay, start, final):
        require(re.fullmatch("[0-9a-f]{16}", digest), "missing fingerprint")
    fit, copy, last, labels, reads, clock = map(positive, fetch(lines, "C"))
    (elapsed,) = map(positive, fetch(lines, "E"))
    charged = fit + copy + labels + reads + clock
    require(last <= copy and block <= clock and charged <= elapsed, "invalid costs")
    return Case(
        seed,
        task,
        panel,
        offset,
        replay,
        start,
        menus,
        batches,
        scores,
        times,
        final,
        (fit, copy, last, labels, reads, clock, elapsed - charged, elapsed),
    )


def decode(folder: Path, arch, phase):
    data = (folder / f"{arch}-{phase}.txt").read_bytes()
    require(data.endswith(b"\n") and b"\r" not in data, "partial record")
    lines = iter(data.decode("ascii").splitlines())
    elapsed, cpu, digest = fetch(lines, "P", arch, phase)
    require(re.fullmatch("[0-9a-f]{64}", digest), "bad executable digest")
    cases = {}
    for offset, seed in enumerate(groups()[phase]):
        for task in TASKS:
            cases[seed, task] = case(lines, phase, seed, offset, task)
    require(next(lines, None) is None, "trailing record")
    wall = positive(elapsed)
    require(wall >= sum(c.costs[-1] for c in cases.values()), "bad elapsed time")
    return cases, wall, positive(cpu), digest
