"""Decode one paired measurement stream and check independent labels."""

import gzip
from dataclasses import dataclass, replace
from hashlib import sha256

from study import (
    CASES,
    LIMITED,
    METHODS,
    TASKS,
    Unit,
    decode,
    labels_and_prior,
    require,
)


@dataclass(frozen=True, slots=True)
class Play:
    action: int
    visits: int
    rows: int
    moves: int
    admitted: int
    tried: int
    peak: int
    stop: str
    ns: int
    hit: int = 0


@dataclass(slots=True)
class Instance:
    unit: Unit
    labels: dict
    plays: dict
    setup: int
    solve: int
    formatting: int

    def score(self, case, name):
        return self.labels[self.plays[*case, name].action]

    def loss(self, case, name):
        return max(self.labels.values()) - self.score(case, name)


def peak(width, b):
    """Peak under a full schedule with no pruning, saturation, or partial stop."""
    require(width >= 1, "empty menu")
    if width == 1:
        return b
    quantum = b // (width - 1).bit_length()
    level = 0
    while width > 2:
        rounds = max(1, quantum // width)
        require(width * rounds <= b, "truncated phase")
        b -= width * rounds
        level += rounds
        width //= 2
    return level + (b + 1) // 2


def check(instance, direct):
    t, labels, plays = instance.unit.task, instance.labels, instance.plays
    legal = sum(1 << x for x in labels)
    for case in CASES:
        p, _, b = case
        ref = plays[*case, "T16"]
        require(replace(plays[*case, "A16"], ns=ref.ns) == ref, "repeat mismatch")
        for m in METHODS + (LIMITED if b == 128 else ()):
            x = plays[*case, m]
            require(x.action in labels and x.ns > 0, "legality or clock")
            if m == "Z":
                work = p * len(labels) if t in "GD" else 0
                require(
                    x == Play(direct[p], 0, 1, work, 0, 0, 0, "direct", x.ns),
                    "prior action",
                )
                continue
            cap = 4 if m.endswith("4") else 16
            admitted = plays[*case, f"T{cap}"].admitted
            k = min(cap, len(labels))
            require(
                x.admitted == admitted
                and admitted.bit_count() == k
                and not admitted & ~legal,
                "admission",
            )
            limit = 32 if t == "R" else 64
            if m in LIMITED:
                require(x.rows <= limit, "row cap")
            require(
                x.hit == (x.visits if m in LIMITED and x.rows == limit else 0),
                "first row limit",
            )
            if x.stop == "rows":
                require(
                    m in LIMITED and x.rows == limit and x.visits < b,
                    "row stop",
                )
            elif x.stop == "proof":
                require(t in "GD" and labels[x.action] == max(labels.values()), "proof")
            else:
                require(x.stop == "budget" and x.visits == b, "budget")
            n = x.tried.bit_count()
            require(
                n
                and not x.tried & ~legal
                and x.peak > 0
                and x.peak + n - 1 <= x.visits <= min(b, x.peak * n)
                and 1 <= x.rows <= x.visits + 1,
                "work",
            )
            if t in "JR":
                require(x.tried == admitted and x.tried >> x.action & 1, "coverage")
                if x.stop == "budget":
                    require(x.peak == peak(k, b), "full peak")
            if t == "R":
                require(
                    8 + x.rows - 1 <= x.moves <= 8 + 7 * (x.rows - 1), "delivery work"
                )
            else:
                old = decode.Result(
                    x.action,
                    x.visits,
                    x.rows,
                    x.moves,
                    x.admitted,
                    x.tried,
                    x.peak,
                    x.ns,
                )
                old.validate(t, labels, (*case, f"T{cap}"))


def parse(batch, data, seen):
    require(data.endswith(b"\n") and b"\r" not in data, "truncated shard")
    lines = iter(data.decode("ascii").splitlines())
    h = sha256()

    def line(tag, size):
        x = next(lines, "").split("\t")
        require(len(x) == size and x[0] == tag, "expected " + tag)
        for i, item in enumerate(x[1:], 1):
            if (tag, i) not in {("B", 1), ("P", 4), ("P", 12), ("E", 3)}:
                require(item.isdecimal() and str(int(item)) == item, "unsigned decimal")
        require(0 < int(x[-1]) < 10**12, "clock")
        if tag == "E":
            require(0 < int(x[2]) < 10**12, "solver clock")
        fields = x[:2] + x[3:-1] if tag == "E" else x[:-1]
        h.update(("\t".join(fields) + "\n").encode())
        return x[1:]

    result = []
    for u in batch:
        t, i, seed, play, setup = line("B", 6)
        require(
            (t, int(i), int(seed), int(play)) == (u.task, u.index, u.seed, u.play),
            "unit",
        )
        plays = {}
        for job in u.jobs():
            x = line("P", 15)
            require(x[:4] == list(map(str, job)), "job order")
            plays[job] = Play(*map(int, x[4:11]), x[11], int(x[13]), int(x[12]))
        count, ns, desc, note = line("E", 5)
        labels, direct = labels_and_prior(u, desc, seen)
        require(len(labels) == int(count) and len(plays) == 160, "unit completeness")
        item = Instance(u, labels, plays, int(setup), int(ns), int(note))
        check(item, direct)
        result.append(item)
    require(next(lines, None) is None, "trailing data")
    return result, h.hexdigest()


def stage(name, schedules, folder, seen, hashes):
    groups = {t: [] for t in TASKS}
    for file, batch in schedules.items():
        if file.split("-")[0] != name:
            continue
        fn = file + ".tsv.gz"
        raw = (folder / fn).read_bytes()
        rows, hashes[fn] = parse(batch, gzip.decompress(raw), seen)
        for x in rows:
            groups[x.unit.task].append(x)
    for entries in groups.values():
        entries.sort(key=lambda u: u.unit.index)
    return groups
