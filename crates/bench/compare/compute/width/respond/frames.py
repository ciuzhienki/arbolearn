"""Register pilot inputs, charge work, and validate the complete record inventory."""

import gzip
import json
import math
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from checks import check_opening, check_samples, require
from compile import HERE, ROOT, hashes, sha
from records import stream

SIZES = {"tune": 64, "probe": 256}
METHODS = (
    "raw",
    "uniform",
    "changed",
    "prior",
    "cue",
    "direct",
    "alarm",
    "known",
    "half",
)
LAWS = (
    "uniform",
    "rim",
    "inside",
    "neighbors",
    "near",
    "captures",
    "weak",
    "diagonal",
    "reset",
)
FIT = 12931802885589072454
MODEL = "791f9690401d7ce5f0bb17f503190b6e32e4aeb0740ac57c44652d6ea646e8f0"
META = ("registration.json", "source.sha256", "lock.json", "clocks.json")
FILES = (*META, "fit.txt", "tune.gz", "probe.gz")
TAGS = ["seat", "onset", "opening", "search", "comparison", "audit"]


def formatted(data):
    return json.dumps(data, sort_keys=True, indent=2) + "\n"


def emit(file, text, create):
    if create:
        with file.open("x", encoding="ascii") as f:
            f.write(text)
    else:
        require(file.read_bytes() == text.encode("ascii"), file.name)


def jobs(stage):
    for i in range(SIZES[stage]):
        for law in range(7 if stage == "tune" else 9):
            prefix = f"respond:v1:{stage}:{i}:{law}:"
            yield (i, law, *(int(sha((prefix + k).encode())[:16], 16) for k in TAGS))


def payload(stage):
    return "".join(" ".join(map(str, row)) + "\n" for row in jobs(stage)).encode(
        "ascii"
    )


def disjoint():
    salts = json.loads((HERE.parent / "alarm/seeds.json").read_bytes())
    seen = {FIT}
    for name, salt in salts.items():
        for game in range(2):
            for i in range(2048 if name == "tune" else 4096):
                seen.update(stream(salt, game, i))
    for stage in SIZES:
        for row in jobs(stage):
            for seed in row[2:]:
                require(seed >= 2**33 and seed not in seen, "input collision")
                seen.add(seed)


def register(path, work):
    old = HERE.parent / "alarm"
    required = {
        (d / f).relative_to(ROOT).as_posix()
        for d, files in (
            (
                HERE,
                "compile.py protocol.md rules.rs respond.rs frames.py checks.py review.py test_respond.py",
            ),
            (old, "audit.py build.py records.py detector.rs seeds.json"),
            (HERE.parent / "verify", "verify.rs model.rs"),
        )
        for f in files.split()
    }
    disjoint()
    if work:
        path.mkdir(parents=True, exist_ok=True)
        require(not any(path.iterdir()), "nonempty records")
        binary = sha((work / "respond").read_bytes())
        binding = work / "compiled.sha256"
        compiled = {
            line.split("  ", 1)[1] for line in binding.read_text().splitlines()[1:]
        }
        emit(binding, hashes(work, ["respond"]) + hashes(ROOT, compiled), False)
        names = compiled | required
    else:
        require(
            {x.name for x in path.iterdir()} == set(FILES)
            and all(x.is_file() and not x.is_symlink() for x in path.iterdir()),
            "inventory",
        )
        binary = json.loads((path / "registration.json").read_bytes())["worker"]
        names = {
            line.split("  ", 1)[1]
            for line in (path / "source.sha256").read_text().splitlines()
        }
    require(
        required <= names
        and all((ROOT / n).resolve().is_relative_to(ROOT) for n in names),
        "source inventory",
    )
    source = hashes(ROOT, names)
    reg = {
        "model": MODEL,
        "fit": FIT,
        "worker": binary,
        "source": sha(source.encode()),
        "jobs": {k: sha(payload(k)) for k in SIZES},
    }
    emit(path / "source.sha256", source, bool(work))
    emit(path / "registration.json", formatted(reg), bool(work))
    if work:
        fit = subprocess.check_output([work / "respond"], input=f"fit {FIT}\n".encode())
        emit(path / "fit.txt", fit.decode("ascii"), True)
    fit = (path / "fit.txt").read_text().splitlines()
    key, steps, ns = map(int, fit[0].split())
    require(key == FIT and steps == 8205813 and ns > 0 and len(fit) == 18, "fit")
    header = (fit[1] + "\n").encode()
    require(sha(header) == MODEL, "regression")
    return header


def collect(stage, path, work, header, workers):
    reg = json.loads((path / "registration.json").read_bytes())
    task = payload(stage)
    require(
        reg["worker"] == sha((work / "respond").read_bytes())
        and reg["jobs"][stage] == sha(task),
        "changed worker or jobs",
    )

    def execute(lines):
        result = subprocess.check_output(
            [work / "respond"], input=header + b"".join(lines)
        )
        return gzip.compress(result, compresslevel=4, mtime=0)

    begin = time.perf_counter_ns()
    lines = task.splitlines(keepends=True)
    middle = len(lines) // 2
    with ThreadPoolExecutor(workers) as pool:
        packed = b"".join(pool.map(execute, (lines[:middle], lines[middle:])))
    with (path / (stage + ".gz")).open("xb") as f:
        f.write(packed)
    return time.perf_counter_ns() - begin


class Batch(NamedTuple):
    steps: int = 0
    partial: int = 0
    net: int = 0
    switch: int = 0
    ns: int = 0
    pairs: int = 0


class Row(NamedTuple):
    index: int
    rule: int
    onset: int
    opportunities: int
    cue: int
    alarm: int
    status: int
    pair: tuple
    common: Counter
    timing: tuple
    batches: tuple
    net: int
    audit_steps: int
    audit_ns: int

    def cost(self, method):
        out = self.common.copy()
        prep, cue, gate, direct, cutoff = self.timing
        observe = {
            4: prep + cue,
            5: prep + direct,
            6: prep + gate + direct * bool(self.alarm),
            8: prep + direct + cutoff,
        }.get(method, 0)
        b = self.batches[method]
        out.update(
            observe_ns=observe,
            steps=b.steps,
            pairs=b.pairs,
            partial=b.partial,
            simulation_ns=b.ns,
        )
        return out


def read_search(file, legal):
    key, *values = next(file).split()
    require(key == "S" and len(values) >= 7, "search")
    status, visits, calls, model_ns, search_ns, a, b = map(int, values[:7])
    require(
        0 <= status <= 4
        and 0 <= model_ns <= search_ns
        and 0 <= calls <= visits + 1
        and 0 <= visits <= 32,
        "search budget",
    )
    if status in (0, 1):
        require(
            (a, b) == (65, 65)
            and legal.bit_count() < 2
            and visits == calls == 0
            and len(values) == 7,
            "inactive",
        )
    else:
        require(
            legal.bit_count() >= 2
            and legal & (1 << a)
            and (visits == 32 or status == 2),
            "search coverage",
        )
        candidates = {}
        for encoded in values[7:]:
            action, n, q = encoded.split(":")
            m = int(action)
            require(
                m not in candidates
                and 0 < int(n) <= visits
                and legal & (1 << m)
                and -1 <= float(q) <= 1,
                "edge",
            )
            candidates[m] = float(q)
        candidates.pop(a, None)
        if status == 4:
            require(b == min(candidates, key=lambda m: (-candidates[m], m)), "rival")
        else:
            require(b == 65 and (status == 2 or not candidates), "no rival")
    return (
        status,
        (a, b),
        Counter(visits=visits, calls=calls, model_ns=model_ns, search_ns=search_ns),
    )


def read_result(file, budget, cue, alarm, law, half):
    samples = []
    batches = [Batch()]
    for _ in range(8):
        key, *fields = next(file).split()
        require(key == "B" and len(fields) == 17, "comparison")
        steps, tail, net, switch, ns, *extra = map(int, fields)
        samples.append(tuple(extra[:4]))
        counts = extra[4:]
        pairs = sum(counts)
        require(
            steps == budget
            and 0 <= tail < 250
            and abs(net) <= 2 * pairs
            and switch == (net > 0)
            and ns > 0,
            "comparison accounting",
        )
        require(
            pairs > 0
            and min(counts) >= 0
            and 0 <= samples[-1][0] < 8
            and counts[samples[-1][0]] > 0
            and pairs * 2 <= steps - tail,
            "complete pairs",
        )
        batches.append(Batch(steps, tail, net, switch, ns, pairs))
    matches = [(6, 5 if alarm else 1), (8, 5 if half else 1)]
    if not cue:
        matches.append((4, 1))
    if law in (0, 8):
        matches.append((7, 1))
    if (law == 1 and cue) or (law in (0, 8) and not cue):
        matches.append((7, 4))
    for a, b in matches:
        require(batches[a]._replace(ns=0) == batches[b]._replace(ns=0), "coupling")
    key, *fields = next(file).split()
    require(key == "A" and len(fields) == 14, "audit")
    steps, ns, a, b, n, *counts = map(int, fields)
    require(
        sum(counts) == 1024
        and min(counts) >= 0
        and 2048 <= steps <= 1024 * 250
        and ns > 0,
        "audit cost",
    )
    net = sum(count * (j % 3 - j // 3) for j, count in enumerate(counts))
    require(
        -1 <= a <= 1 and -1 <= b <= 1 and counts[3 * (a + 1) + b + 1] > 0, "first pair"
    )
    return tuple(batches), net, steps, ns, samples, (a, b, n)


def parse(file, job):
    key, *fields = next(file).split()
    require(
        key == "H" and len(fields) == 30 and tuple(map(int, fields[:8])) == job,
        "history key",
    )
    i, law, seat, c, *_ = job
    hist, prep, cue_ns, gate, direct, cue, alarm, n, own, opp, legal = map(
        int, fields[8:19]
    )
    path = bytes.fromhex(fields[19])
    forecast = tuple(map(float, fields[20:28]))
    half, cutoff = map(int, fields[28:])
    changed = 0.0
    for x in forecast[1:]:
        changed += x
    require(cutoff >= 0 and half == (changed > forecast[0]), "posterior gate")
    require(
        0 < len(path) <= 39 + seat % 2
        and max(path) <= 64
        and 0 <= alarm <= n <= 20
        and cue in (0, 1),
        "history",
    )
    require(
        min(hist, prep, cue_ns, gate, direct) >= 0
        and all(math.isfinite(x) and x >= 0 for x in forecast)
        and forecast[0] == 6
        and forecast[-1] == 0,
        "prediction",
    )
    status, pair, shared = read_search(file, legal)
    require(
        (status == 0) == path.endswith(bytes([64, 64]))
        and (status == 0 or len(path) == 39 + seat % 2),
        "opening stop",
    )
    shared.update(roots=1, active=int(status == 4), history=len(path), history_ns=hist)
    if status == 4:
        batches, net, steps, ns, samples, truth = read_result(
            file, 4096 - len(path), cue, alarm, law, half
        )
    else:
        batches = (Batch(),) * 9
        net = steps = ns = 0
    board = check_opening(job, path, n, cue, alarm, forecast, (own, opp, legal))
    if i % 32 == 0 and status == 4:
        check_samples(board, job, pair, forecast, cue, alarm, half, samples, truth)
    return Row(
        i,
        law,
        c % 9,
        n,
        cue,
        alarm,
        status,
        pair,
        shared,
        (prep, cue_ns, gate, direct, cutoff),
        batches,
        net,
        steps,
        ns,
    )


def read(path, stage):
    with gzip.open(path / (stage + ".gz"), "rt", encoding="ascii") as f:
        rows = [parse(f, job) for job in jobs(stage)]
        require(next(f, None) is None, "extra rows")
    return rows
