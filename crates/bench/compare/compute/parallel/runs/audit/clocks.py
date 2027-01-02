"""Reconstruct the registered work and clock positions from the two host transcripts."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

RUNS = Path(__file__).resolve().parent.parent
HOSTS = ("aarch64", "x86_64")
ORDERS = ("ab", "ba")
PANELS = range(8)
LAKE = ("teacher", "lookup")
CASES = [(c, 32) for c in (*LAKE, "one", "pairs", "cycle", "unique", "mask")]
CASES += [(c, 2) for c in ("late", "rare", "unique", "tiny", "narrow8", "narrow64")]
BLOCK = "X" + "XYYX" + "XXXX" + "Y" + "YYYY" + "YXXY"
SWAP = str.maketrans("XY", "YX")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(directory):
    files = {}
    for row in (RUNS / "records.sha256").read_text().splitlines():
        digest, name = row.split()
        host = Path(name).stem
        require(
            host in HOSTS and name == host + ".jsonl" and host not in files,
            "Unexpected record name",
        )
        blob = (directory / name).read_bytes()
        require(
            hashlib.sha256(blob).hexdigest() == digest, f"SHA-256 mismatch for {name}"
        )
        files[host] = blob
    require(len(files) == len(HOSTS), "Need both host records")
    return files


def seeds():
    keys = list(map(bytes.fromhex, (RUNS / "reveal.txt").read_text().split()))
    commits = (RUNS / "commitments.txt").read_text().split()
    require(
        len(keys) == len(set(keys)) == 8 and all(len(k) == 32 for k in keys),
        "Invalid panel keys",
    )
    require(
        [hashlib.sha256(k).hexdigest() for k in keys] == commits, "Commitment mismatch"
    )

    def draw(key, label):
        digest = hashlib.sha256(key + b"/batch-repeat/" + label).digest()
        return int.from_bytes(digest[:8], "big")

    panels = [
        (draw(k, b"seeds") if p else 37, draw(k, b"timing")) for p, k in enumerate(keys)
    ]
    used = {s + lane for s, _ in panels for lane in range(8)}
    require(len(used) == 64 and max(used) < 2**64, "Seed overlap or overflow")
    return panels


class Work(NamedTuple):
    calls: int
    roots: int
    adjacent: int
    distinct: int
    solved_b: int
    visits_a: int
    visits_b: int


def count(groups, budget, masked):
    roots = sum(map(len, groups))
    adjacent = sum(1 for g in groups for _ in groupby(g))
    distinct = sum(len(set(g)) for g in groups)
    solved = sum(
        len(g) if masked or 2 * len(set(g)) > len(g) else len(set(g)) for g in groups
    )
    return Work(
        len(groups), roots, adjacent, distinct, solved, roots * budget, solved * budget
    )


def numbers(field):
    return tuple(map(int, field.split(","))) if field else ()


def workload(tags):
    live = numbers(tags["model"][0][2])
    actions = {int(p): int(a) for p, a in tags["label"]}
    require(set(actions) == set(live) and len(live) == 11, "Live states differ")
    waves = []
    for i, (n, states, choices, _, _) in enumerate(tags["wave"]):
        ids = tuple(int(s, 16) for s in states)
        require(
            i == int(n)
            and len(ids) == 8
            and tuple(actions[s] for s in ids) == tuple(map(int, choices)),
            f"Invalid wave {i}",
        )
        waves.append(ids)
    missed = numbers(tags["missing"][0][0])
    require(
        len(waves) == 128
        and set(missed) == set(live).difference(*waves)
        and len(set(missed)) == len(missed),
        "Incomplete coverage",
    )

    roots = {(c, int(b)): numbers(s) for c, b, s in tags["roots"]}
    full = roots["unique", 32]
    require(
        len(full) == len(set(full)) == 64 and 0 <= min(full) <= max(full) <= 255,
        "Invalid state IDs",
    )
    layouts = {
        "mask": full[:1] * 64,
        "one": full[:1] * 64,
        "pairs": tuple(x for x in full[:32] for _ in range(2)),
        "cycle": full[:32] * 2,
        "unique": full,
        "late": full[:32] + full[:31] + (full[32],),
        "rare": full[:63] + (full[62],),
        "tiny": full[:8],
        "narrow8": full[:8],
        "narrow64": full,
    }
    expected = {(c, b): layouts[c] for c, b in CASES if c not in LAKE}
    require(roots == expected, "Incorrect synthetic roots")
    work = {(c, b): count([ids], b, c == "mask") for (c, b), ids in roots.items()}
    work["teacher", 32] = count(waves + ([missed] if missed else []), 32, False)
    work["lookup", 32] = count([live], 32, False)
    return work


@dataclass(frozen=True, slots=True)
class Call:
    source: str
    stage: str
    cost: int
    release: int
    collect: int


@dataclass
class Sample:
    calls: list[Call]
    extra: dict[str, int]
    work: Work
    pairs: int

    def total(self, source, stage, release=False):
        base = self.extra[source] if stage == "cold" else 0
        key = "first" if stage == "cold" else stage
        return base + sum(
            x.cost + release * x.release
            for x in self.calls
            if x.source == source and x.stage == key
        )

    def ratio(self, stage, release=False):
        return Fraction(
            self.total("b", stage, release), self.total("a", stage, release)
        )

    def control(self, source):
        return Fraction(self.total(source, "inner"), self.total(source, "outer"))


def split(rows, case, order, pattern, extra, work):
    """Reverse the two physical roles before computing warm totals or controls."""
    name, budget = case
    pairs = 1 if budget == 32 else 8 if name in ("tiny", "narrow8") else 2
    sequence = "XY"
    for bit in range(pairs):
        for flip in (0, 1):
            swap = flip ^ ((pattern >> bit) & 1)
            sequence += BLOCK.translate(SWAP) if swap else BLOCK
    require(len(rows) == len(sequence), f"Wrong number of clocks for {case}")
    calls = []
    for i, (index, slot, *clocks) in enumerate(rows):
        require(
            int(index) == i and slot == sequence[i], f"Unexpected slot {i} in {case}"
        )
        pos = (i - 2) % 18
        if i < 2:
            stage = "first"
        elif pos in (0, 9):
            stage = "transition"
        elif 1 <= pos <= 4 or pos >= 14:
            stage = "main"
        elif pos in (5, 8, 10, 13):
            stage = "outer"
        else:
            stage = "inner"
        ticks = tuple(map(int, clocks))
        require(len(ticks) == 4 and min(ticks) >= 0 and ticks[1] > 0, "Invalid clock")
        source = order[0] if slot == "X" else order[1]
        calls.append(Call(source, stage, sum(ticks[:3]), ticks[3], ticks[1]))
    for source in "ab":
        actual = Counter(x.stage for x in calls if x.source == source)
        wanted = Counter(
            first=1,
            transition=2 * pairs,
            main=8 * pairs,
            outer=4 * pairs,
            inner=4 * pairs,
        )
        require(actual == wanted, f"Unbalanced block for {case}")
    return Sample(calls, extra, work, pairs)


def process(order, output, params):
    tags = defaultdict(list)
    for row in output.splitlines():
        key, *fields = row.split("\t")
        tags[key].append(fields)
    seed, pattern = params
    require(tags["panel"] == [["3", str(seed), str(pattern)]], "Panel header mismatch")
    work = workload(tags)
    model = sum(map(int, tags["model"][0][:2]))
    prep = {
        k: dict(zip(order, map(int, (x, y)), strict=True)) for k, x, y in tags["pack"]
    }
    init = model + sum(sum(t.values()) for t in prep.values())
    clocks = defaultdict(list)
    for case, budget, *clock in tags["time"]:
        clocks[case, int(budget)].append(clock)
    require(
        set(clocks) == set(CASES) and len(tags["time"]) == 2 * 571, "Incomplete cases"
    )
    require(len(tags["report"]) == len(CASES), "Incomplete reports")
    data = {}
    for i, (c, b, v, _size, _digest) in enumerate(tags["report"]):
        k = (c, int(b))
        bit = max(0, i - 1)
        expected = ((pattern >> bit) | (pattern << (64 - bit))) % (1 << 64)
        require(int(v) == expected and list(clocks)[i] == k, f"Wrong pattern for {k}")
        cold = {s: model + prep[c][s] for s in "ab"} if c in LAKE else {}
        data[k] = split(clocks[k], k, order, expected, cold, work[k])
    identity = [tags[t] for t in ("label", "missing", "wave", "roots", "report")]
    return data, identity, init


@dataclass
class Host:
    samples: dict
    cost: dict
    visits: dict
    gaps: dict


def replay(machine, blob, panels, reference):
    meta, *procs = map(json.loads, blob.splitlines())
    cpu_id, nice = (2, 0) if machine == "aarch64" else (5, 15)
    require(
        (meta["architecture"], meta["cpu"], meta["nice"]) == (machine, cpu_id, nice),
        "Host mismatch",
    )
    require(
        len(procs) == 18 and all(p[1] == ["--check"] for p in procs[:2]),
        "Invalid process count",
    )
    by_panel = {}
    visits = Counter()
    gaps = {"all": [], "with release": [], "before release": []}
    timed = 0
    for i, (order, args, _, wall, cpu, _, output) in enumerate(procs[2:]):
        p = i // 2
        expected = ["--panel", *map(str, panels[p])]
        require(
            order == ORDERS[(p + i) % 2] and args == expected, "Incorrect process order"
        )
        group, sig, init = process(order, output, panels[p])
        require(
            sig == reference.setdefault(p, sig), f"Transcript mismatch at panel {p}"
        )
        by_panel[p, order] = group
        before = release = 0
        for sample in group.values():
            for x in sample.calls:
                before += x.cost
                release += x.release
                visits[x.source] += (
                    sample.work.visits_a if x.source == "a" else sample.work.visits_b
                )
        total = init + before + release
        require(total <= wall, "Timed intervals exceed process duration")
        timed += total
        gaps["all"].append(total - cpu * 1000)
        gaps["with release"].append(before + release - cpu * 1000)
        gaps["before release"].append(before - cpu * 1000)
    cost = {
        "elapsed_ns": sum(p[3] for p in procs),
        "cpu_us": sum(p[4] for p in procs),
        "preflight_ns": procs[0][3] + procs[1][3],
        "timed_ns": timed,
        "peak_kib": max(p[5] for p in procs),
        "resolution_ns": meta["resolution_ns"],
    }
    return Host(by_panel, cost, dict(visits), gaps)
