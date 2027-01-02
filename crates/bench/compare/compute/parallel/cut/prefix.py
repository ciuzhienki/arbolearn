"""Recover the evidence at the first two cuts without running a model or solver."""

import gzip
import json
import math
import struct
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CUT = HERE.parents[1] / "width/cut"
PLAN = "864c7b78e5a5fb45cc31f69e077417648b07ec1d35b457beef4aa2890ff4f3d3"
FILES = ("search.gz", "labels.gz")
CLOCKS = {"H": (7, 1), "P": (4, 2), "S": (15, 2), "E": (2, 1)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inventory(path):
    return {line[66:]: line[:64] for line in path.read_text().splitlines()}


def plan():
    # The original study separately restores and verifies its 177 source files.
    manifest = HERE / "plan.sha256"
    require(sha256(manifest.read_bytes()).hexdigest() == PLAN, "changed plan")
    for name, digest in inventory(manifest).items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    frozen = json.loads((CUT / "freeze.json").read_bytes())
    for key, name in (
        ("sources", "source.sha256"),
        ("protocol", "protocol.md"),
        ("commitments", "commitments.json"),
    ):
        require(sha256((CUT / name).read_bytes()).hexdigest() == frozen[key], name)
    commitment = json.loads((CUT / "commitments.json").read_bytes())["screen"]
    salt = bytes.fromhex(json.loads((CUT / "reveals.json").read_bytes())["screen"])
    require(sha256(salt).hexdigest() == commitment, "wrong salt")
    return salt


def stable(lines):
    """Strip only the clock fields in the original digest format."""
    digest = sha256()
    for line in lines:
        fields = line.split()
        require(fields, "empty record")
        if fields[0] in CLOCKS:
            size, n = CLOCKS[fields[0]]
            require(
                len(fields) == size and all(int(x) >= 0 for x in fields[-n:]),
                "invalid clock",
            )
            line = " ".join(fields[:-n])
        digest.update(line.encode("ascii") + b"\n")
    return digest.hexdigest()


def records(folder, fresh):
    require(folder.is_dir(), f"missing compute-cut records in {folder}")
    require(
        {f.name for f in folder.iterdir()} == set(FILES),
        "expected search.gz and labels.gz",
    )
    raw = inventory(CUT / "records.sha256")
    decisions = inventory(CUT / "decisions.sha256")
    for name in FILES:
        path = folder / name
        require(path.is_file() and not path.is_symlink(), f"invalid file {name}")
        data = path.read_bytes()
        if not fresh:
            require(
                sha256(data).hexdigest() == raw[name], f"archive mismatch in {name}"
            )
        lines = gzip.decompress(data).decode("ascii").splitlines()
        require(stable(lines) == decisions[name], f"decision mismatch in {name}")
        yield iter(lines)


def labels(task, seed, text):
    if task == "D":
        kind, field, mask, player, scores, text = text.split("|")
        require(kind == "D" and int(field) == seed, "wrong board key")
        claimed = int(mask)
        require(0 <= claimed < 1 << 24 and claimed.bit_count() == 8, "wrong edge count")
    pairs = [item.split(":") for item in text.split(",")]
    truth = {int(a): int(y) for a, y in pairs}
    require(len(truth) == len(pairs) == 16, "expected 16 labels")
    if task == "L":
        require(
            set(truth) == set(range(16))
            and all(-(2**20) <= v <= 0 for v in truth.values()),
            "route labels",
        )
        return truth, {a: 1 for a in truth}
    require(
        set(truth) == {i for i in range(24) if not claimed & (1 << i)}, "illegal edges"
    )
    faces = []
    for i in range(9):
        left = 12 + 4 * (i // 3) + i % 3
        faces.append({i, i + 3, left, left + 1}.intersection(truth))
    a, b = map(int, scores.split(","))
    require(
        int(player) in (0, 1) and min(a, b) >= 0 and a + b == faces.count(set()),
        "wrong score",
    )
    if int(player):
        a, b = b, a
    require(all(a <= v <= 9 - b for v in truth.values()), "board labels")
    # Closing at least one box lets the same mover play the reply.
    return truth, {i: 1 if {i} in faces else -1 for i in truth}


def binary(bits):
    x = struct.unpack(">d", int(bits, 16).to_bytes(8, "big"))[0]
    require(math.isfinite(x), "nonfinite price")
    return Fraction(x)


def best(scores, count):
    return sorted(scores, key=lambda i: (-scores[i], i))[:count]


def mask(slots):
    return sum(1 << i for i in slots)


def prefix(row, truth):
    require(len(row) == 15 and int(row[4]) == 32 and int(row[11]) == 4, "wrong budget")
    require(int(row[9]) == int(row[10]) == mask(truth), "unvisited root action")
    info, *quotes = row[12].split("|")
    counts, *cuts = info.split("/")
    head, *visit = counts.split(",")
    order, number = zip(*(map(int, p.split(":")) for p in visit), strict=True)
    require(len(order) == 16 and set(order) == truth.keys(), "wrong legal actions")
    require(sorted(number) == [1] * 8 + [2] * 4 + [4] * 4, "wrong visit schedule")
    solved, survivors, _ = map(int, head.split(":"))
    require(len(cuts) == 2 and not solved, "proof or extra cut")
    live, start, blocks = (1 << 16) - 1, 0, []
    for n, line in enumerate(cuts, 1):
        end, kept = map(int, line.split(":"))
        require(end == 16 if n == 1 else end == 24, "cut boundary")
        block = {}
        for quote in quotes[start:end]:
            i, count, base, scale, raw, price, sign = quote.split(":")
            i = int(i)
            require(
                int(count) == n and raw == price and int(sign) == 0,
                "changed input price",
            )
            require(0 <= i < 16 and i not in block, "invalid slot")
            block[i] = (binary(base), binary(scale), binary(raw))
        require(mask(block) == live, "missing or revived slot")
        require(
            len({scale for _, scale, _ in block.values()}) == 1
            and all(scale > 0 and base <= 0 for base, scale, _ in block.values()),
            "priority or scale",
        )
        rank = {i: p + scale * v for i, (p, scale, v) in block.items()}
        require(mask(best(rank, len(block) // 2)) == kept, "cut mismatch")
        live, start = kept, end
        blocks.append(block)
    # The cuts store slot masks. The final trace stores an action mask.
    require(live == mask(i for i, x in enumerate(number) if x == 4), "slot leaders")
    require(
        survivors == mask(a for a, x in zip(order, number, strict=True) if x == 4),
        "action leaders",
    )
    return order, blocks, live


@dataclass(frozen=True)
class Slot:
    index: int
    action: int
    base: Fraction
    scale: Fraction
    u: Fraction
    q: Fraction
    sign: int
    label: int

    @property
    def direction(self):
        return self.sign * ((self.q > self.u) - (self.q < self.u))

    def estimate(self, slopes):
        """Interpolate in root units, with slopes expressed in quarters."""
        weight = slopes[self.direction < 0]
        return self.u + (self.q - self.u) * Fraction(weight, 4)


def evidence(task, rich, truth, sign, trials):
    order, (first, second), live = prefix(trials["T16"], truth)
    for name in ("M16", "W16", "C16"):
        require(
            prefix(trials[name], truth) == (order, [first, second], live),
            "different first two cuts",
        )
    unit = 2**20 if task == "L" else 1
    slots = []
    for i, (base, scale, t) in second.items():
        prior, _, old = first[i]
        require(base == prior, "prior changed")
        u, q = unit * old, unit * (2 * t - old)
        action = order[i]
        for x in (u, q):
            if task == "L":
                require(
                    -(2**20) <= x <= truth[action] and x.denominator == 1,
                    "infeasible route",
                )
            else:
                require(
                    0 <= x <= 9 and (x * (4 if rich else 1)).denominator == 1,
                    "infeasible board score",
                )
        slot = Slot(i, action, prior, scale / unit, u, q, sign[action], truth[action])
        better = max if slot.sign > 0 else min
        require(
            slot.estimate((2, 0)) == better(u, unit * t)
            and slot.estimate((4, 0)) == better(u, q),
            "wrong direction",
        )
        slots.append(slot)
    return slots, live


def read(folder, fresh=False):
    salt = plan()
    search, oracle = records(folder, fresh)
    for index, task in product(range(32), "LFDR"):
        header = next(search).split()[:-1]
        require(next(oracle).split()[:-1] == header, "misaligned records")
        code, name, i, attempt, seed, key = header
        require(code == "H" and name == task and int(i) == index, "wrong header")
        token = sha256(salt + f"cut/{task}/{i}/{attempt}".encode("ascii")).digest()
        require(
            struct.unpack("<QQ", token[:16]) == (int(seed), int(key)), "seed mismatch"
        )
        description = next(oracle)
        if task in "LD":
            truth, sign = labels(task, int(seed), description)
        for prior, rich, budget in product((0, 1), (0, 1), (32, 128)):
            require(next(search) == f"B {prior} {rich} {budget}", "wrong block")
            timing = []
            for _ in range(4):
                tag, method, ns, _diag = next(search).split()
                require(tag == "P", "missing timing repeat")
                if method == "T16":
                    timing.append(int(ns))
            size = 7 if task == "R" or (task == "F" and budget == 32) else 6
            block = [next(search) for _ in range(size)]
            if task not in "LD" or budget != 32:
                continue
            trials = {r[1]: r for r in map(str.split, block)}
            require(
                len(trials) == 6 and all(r[0] == "S" for r in trials.values()),
                "duplicate or missing trial",
            )
            slots, live = evidence(task, rich, truth, sign, trials)
            native = trials["T16"]
            work = list(map(int, native[4:9]))
            timing.append(int(native[-2]))
            require(len(timing) == 3 and min(timing) > 0, "native timing")
            yield (
                task,
                index,
                prior,
                rich,
                slots,
                live,
                truth,
                int(native[2]),
                int(trials["Z"][2]),
                work,
                median(timing),
            )
        for stream in (search, oracle):
            require(next(stream).startswith("E "), "end of trial")
    require(
        next(search, None) is None and next(oracle, None) is None, "extra observation"
    )
