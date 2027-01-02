"""Reconstruct the workload and legal choices independently."""

import gzip
import sys
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256

import boxes
import schedule
from design import CASES, HERE, METHODS, SHARDS, TASKS, Unit, require

sys.path.insert(0, str(HERE.parent / "agreement"))
try:
    import panels
finally:
    sys.path.pop(0)


@dataclass(frozen=True, slots=True)
class Result:
    action: int
    visits: int
    rows: int
    moves: int
    admitted: int
    tried: int
    peak: int
    ns: int

    def validate(self, task, labels, job):
        p, r, b, m = job
        mask = sum(1 << a for a in labels)
        require(self.action in labels and self.ns > 0, "illegal action or time")
        extra = p * len(labels) if task != "J" else 0
        if m == "Z":
            require(
                self == Result(self.action, 0, 1, extra, 0, 0, 0, self.ns),
                "direct work",
            )
            return
        cap = int(m[1:])
        require(
            self.admitted.bit_count() == min(cap, len(labels))
            and self.admitted & ~mask == 0,
            "candidate set",
        )
        k = self.tried.bit_count()
        require(k > 0 and self.tried & ~mask == 0 and self.peak > 0, "visited set")
        require(
            self.peak + k - 1 <= self.visits <= min(b, k * self.peak)
            and 1 <= self.rows <= self.visits + 1,
            "search work",
        )
        copies = 4 if r else 1
        if task == "G":
            require(
                extra <= self.moves <= (12 * p + 26 * copies) * self.rows, "playouts"
            )
        elif task == "D":
            cost = copies + p
            require(
                self.moves % cost == 0
                and 16 + self.rows - 1
                <= self.moves // cost
                <= 16 + 15 * (self.rows - 1),
                "edge copies",
            )
        else:
            require(
                self.moves % copies == 0
                and 12 + self.rows - 1
                <= self.moves // copies
                <= 12 + 11 * (self.rows - 1),
                "job copies",
            )


@dataclass(slots=True)
class Outcome:
    unit: Unit
    labels: dict
    plays: dict
    setup: int
    solve: int
    formatting: int

    def loss(self, case, method):
        return max(self.labels.values()) - self.labels[self.plays[*case, method].action]


def validate_labels(unit, text, seen):
    t = unit.task
    if t == "G":
        values = panels.verify(False, unit.seed, 0, text)
        identity = tuple(text.split("|")[3:5])
    elif t == "D":
        values = boxes.verify(unit.seed, text)
        identity = boxes.key(unit.seed)
    else:
        values = schedule.verify(unit.seed, text)
        identity = tuple(sorted(schedule.world(unit.seed)))
    require((t, identity) not in seen, "repeated task")
    seen.add((t, identity))
    require(all(q == int(q) for q in values.values()), "non-integer label")
    return {a: int(q) for a, q in values.items()}


def game_choices(text, labels, play):
    """Recompute the one-ply mobility prior with an explicit grid."""
    corners = {0, 7, 56, 63}
    own, enemy = [int(x, 16) for x in text.split("|")[3:5]]

    def moves(me, them):
        for a in range(64):
            if (me | them) >> a & 1:
                continue
            captured = 0
            for dr, dc in (
                (-1, -1),
                (-1, 0),
                (-1, 1),
                (0, -1),
                (0, 1),
                (1, -1),
                (1, 0),
                (1, 1),
            ):
                row, col = divmod(a, 8)
                line = 0
                while 0 <= (row := row + dr) < 8 and 0 <= (col := col + dc) < 8:
                    cell = 1 << (8 * row + col)
                    if not cell & them:
                        if cell & me:
                            captured |= line
                        break
                    line |= cell
            if captured:
                yield a, captured

    scores = {}
    for a, flips in moves(own, enemy):
        replies = dict(moves(enemy ^ flips, own | flips | (1 << a)))
        scores[a] = Fraction(
            4 if a in corners else 1,
            1 + len(replies) + 3 * len(corners.intersection(replies)),
        )
    require(scores.keys() == labels.keys(), "board support")
    order = sorted(scores)
    panels.Stream((1 << 64) - 1 - play).shuffle(order)
    return order[0], max(order, key=scores.get)


def validate_unit(u, plays, labels, text):
    require(len(plays) == len(CASES) * len(METHODS), "incomplete unit")
    if u.task == "G":
        direct = game_choices(text, labels, u.play)
    else:
        direct = (boxes if u.task == "D" else schedule).choices(u.seed, u.play)
    for p, r, b in CASES:
        for m in METHODS:
            key = (p, r, b, m)
            row = plays[key]
            row.validate(u.task, labels, key)
            if m == "Z":
                require(row.action == direct[p], "direct choice")
            elif m[0] in "WM":
                ref = plays[p, r, b, "T" + m[1:]]
                require(row.admitted == ref.admitted, "changed root admission")


def decode(batch, data, seen):
    require(data.endswith(b"\n") and b"\r" not in data, "truncated shard")
    records = iter(data.decode("ascii").splitlines())
    digest = sha256()

    def entry(tag, length):
        fields = next(records, "").split("\t")
        require(len(fields) == length and fields[0] == tag, "schedule " + tag)
        for i, x in enumerate(fields[1:], 1):
            if (tag, i) in {("E", 3), ("B", 1), ("P", 4)}:
                continue
            require(x.isdecimal() and str(int(x)) == x, "integer field")
        require(0 < int(fields[-1]) < 10**12, "clock")
        if tag == "E":
            require(0 < int(fields[2]) < 10**12, "solver clock")
        stable = fields[:2] + fields[3:-1] if tag == "E" else fields[:-1]
        digest.update(("\t".join(stable) + "\n").encode())
        return fields[1:]

    result = []
    for unit in batch:
        t, i, seed, play, build = entry("B", 6)
        require(
            (t, int(i), int(seed), int(play))
            == (unit.task, unit.index, unit.seed, unit.play),
            "unit key",
        )
        plays = {}
        for job in unit.jobs():
            fields = entry("P", 13)
            require(fields[:4] == list(map(str, job)), "job order")
            plays[job] = Result(*map(int, fields[4:]))
        count, ns, text, notes = entry("E", 5)
        labels = validate_labels(unit, text, seen)
        require(int(count) == len(labels), "incomplete scoring")
        validate_unit(unit, plays, labels, text)
        result.append(Outcome(unit, labels, plays, int(build), int(ns), int(notes)))
    require(next(records, None) is None, "extra record")
    return result, digest.hexdigest()


def read(stage, shards, folder, seen):
    groups = {t: [] for t in TASKS}
    hashes = {}
    try:
        require(len(shards) == SHARDS, "shard count")
        for i, batch in enumerate(shards):
            path = folder / f"{stage}-{i}.tsv.gz"
            require(
                path.is_file() and not path.is_symlink(),
                "missing or linked " + path.name,
            )
            parsed, hashes[path.name] = decode(
                batch, gzip.decompress(path.read_bytes()), seen
            )
            for u in parsed:
                groups[u.unit.task].append(u)
    finally:
        panels.close()
    for items in groups.values():
        items.sort(key=lambda x: x.unit.index)
    return groups, hashes
