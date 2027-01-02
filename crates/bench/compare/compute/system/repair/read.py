"""Check checkpoints, live masks, controls, recovered tails, and host labels."""

import re
import sys
from dataclasses import dataclass

from run import BASE, groups

sys.path.insert(1, str(BASE))
from decode import TASKS, fetch, positive, require, words

SYNC = f"{sum(1 << i for i in range(6, 64, 7)):016x}"


@dataclass
class Branch:
    fit: int
    checkpoint: int
    choices: str
    loss: tuple
    labels: dict
    cut: tuple
    end: tuple
    reset: int
    tail: int

    def outcome(self):
        return self.loss, self.cut, self.end


@dataclass
class Case:
    panel: str
    offset: int
    seed: str
    task: str
    replay: str
    start: str
    masks: tuple
    arms: list
    witness: dict
    witness_time: int
    elapsed: int

    @property
    def times(self):
        return [a.fit for a in self.arms]

    def matched(self, other):
        for item in ("panel", "offset", "seed", "task", "replay", "start", "masks"):
            require(getattr(self, item) == getattr(other, item), f"different {item}")


def binary(text, size):
    words(text, size)
    return tuple(text[i : i + 8] for i in range(0, len(text), 8))


def state(lines, key):
    row = fetch(lines, "H", key)
    require(
        len(row) == 4 and all(re.fullmatch("[0-9a-f]{64}", x) for x in row),
        "invalid state",
    )
    return tuple(row)


def branch(lines, index, task, singles):
    clock, size, syncs, actions = fetch(lines, "R", index)
    require(syncs == SYNC, "wrong update or target copy")
    require(len(actions) == len(TASKS[task]), "choice count")
    for i, (width, slot) in enumerate(zip(TASKS[task], actions, strict=True)):
        legal = ("10", "20")[i] if task == "control" else "01234"[:width]
        require(slot in legal, "illegal action")
    (raw,) = fetch(lines, "L")
    loss = binary(raw, 64)
    require(all(x >= 0 for x in words(raw, 64)), "negative loss")
    labels = {}
    for step in range(1, 65):
        if index == 2 or (index == 3 and step in singles):
            (row,) = fetch(lines, "Y", step)
            labels[step] = binary(row, 4)
    cut, end = state(lines, "cut"), state(lines, "end")
    reset = tail = 0
    if index != 1:
        duration, replay, suffix = fetch(lines, "J")
        reset, tail = positive(duration), positive(replay)
        require(loss[31:] == binary(suffix, 33), "resumed losses differ")
        require(
            cut == state(lines, "restored") and end == state(lines, "resumed"),
            "resumed state differs",
        )
    return Branch(
        positive(clock), positive(size), actions, loss, labels, cut, end, reset, tail
    )


def case(lines, panel, seed, offset, task):
    require(not fetch(lines, "S", seed, task), "case header")
    replay, start, flags = fetch(lines, "D")
    require(
        all(re.fullmatch("[0-9a-f]{16}", x) for x in [replay, start]), "replay identity"
    )
    require(re.fullmatch("[0-9a-f]{64}", flags), "continuation length")
    if task == "control":
        require(flags == "2" * 64, "control exposure")
    if task == "inventory":
        require(flags == "f" * 64, "inventory exposure")
    masks = tuple(int(x, 16) for x in flags)
    singles = {
        step: m.bit_length() - 1
        for step, m in enumerate(masks, 1)
        if m.bit_count() == 1
    }
    order = [(i + offset) % 4 for i in range(4)]
    arms = {i: branch(lines, i, task, singles) for i in order}
    for k in (1, 2) if singles else (1, 2, 3):
        require(
            arms[0].outcome() == arms[k].outcome()
            and arms[0].choices == arms[k].choices,
            "native control mismatch",
        )
    witness = {}
    for step, slot in singles.items():
        regular, terminal, pair = [binary(item, 4) for item in fetch(lines, "W", step)]
        require(regular == arms[2].labels[step], "different detached labels")
        for i in range(4):
            if i != slot:
                require(
                    regular[i] == terminal[i] == pair[i] == arms[3].labels[step][i],
                    "terminal mismatch",
                )
        witness[step] = (
            regular[slot],
            terminal[slot],
            pair[slot],
            arms[3].labels[step][slot],
        )
    (witness_time,) = map(positive, fetch(lines, "V"))
    (elapsed,) = map(positive, fetch(lines, "E"))
    require(
        sum(x.fit + x.reset + x.tail for x in arms.values()) + witness_time <= elapsed,
        "invalid costs",
    )
    return Case(
        panel,
        offset,
        seed,
        task,
        replay,
        start,
        masks,
        [arms[i] for i in range(4)],
        witness,
        witness_time,
        elapsed,
    )


def decode(folder, arch, phase):
    data = (folder / f"{arch}-{phase}.txt").read_bytes()
    require(data.endswith(b"\n") and b"\r" not in data, "partial record")
    lines = iter(data.decode("ascii").splitlines())
    elapsed, cpu, digest = fetch(lines, "P", arch, phase)
    require(re.fullmatch("[0-9a-f]{64}", digest), "bad executable digest")
    cases = {}
    for offset, seed in enumerate(groups()[phase]):
        for task in TASKS:
            cases[seed, task] = case(lines, phase, seed, offset, task)
    (hashes,) = map(positive, fetch(lines, "K"))
    require(next(lines, None) is None, "trailing record")
    wall = positive(elapsed)
    require(wall >= sum(c.elapsed for c in cases.values()), "bad elapsed time")
    return cases, wall, positive(cpu), digest, hashes
