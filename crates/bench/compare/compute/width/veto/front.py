"""Bind old evidence ranks and create a request only after the first switch."""

import csv
import gzip
import io
import json
import math
import secrets
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns as now
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "evidence"
sys.path.insert(0, str(OLD))
import ledger
import priority
from frames import check_game, games, prefix
from jobs import BLIND, as_json, digest, emit, hashes, require, seed
from ledger import ROOT, jobs, stage

sys.path.insert(0, str(HERE))
SIZE = 24576
META = ("source.sha256", "registration.json", "seeds.json", "frozen.json")
FILES = (
    *META,
    "fit.txt",
    "a.front.gz",
    "b.front.gz",
    "a.txt.gz",
    "b.txt.gz",
    "replay.tsv",
)
ZERO = " ".join(["0"] * 16) + "\n"


def words(salt, i, j, start=0, stop=3):
    return tuple(seed(f"veto:{salt}:{i}:{j}:{k}") for k in range(start, stop))


def distinct(salts):
    require(set(salts) == set(BLIND) and len(set(salts.values())) == 2, "salts")
    old = json.loads((OLD / "seeds.json").read_bytes())
    fit = seed("fit:" + ledger.old()["fit"])
    seen = set(jobs.previous())
    seen.add(fit)
    for p, n in jobs.PANELS.items():
        seen.update(
            x
            for batch in jobs.blocks(ledger.old()[p], n)
            for row in batch
            for x in row[:8]
        )
    earlier = json.loads((ledger.SLICE / "seeds.json").read_bytes())
    for p in stage.SIZE:
        seen.update(
            x for batch in stage.blocks(p, earlier[p]) for row in batch for x in row[:6]
        )
    for p in BLIND:
        seen.update(x for batch in ledger.blocks(p, old) for row in batch for x in row)
    for salt in salts.values():
        require(len(salt) == 64 and bytes.fromhex(salt).hex() == salt, "salt")
        for i in range(SIZE):
            for j in range(9):
                for item in words(salt, i, j, 0, 3 if j == 8 else 13):
                    require(item >= 2**32 and item not in seen, "duplicate stream")
                    seen.add(item)
    return fit


def dependencies():
    for folder, names in (
        (OLD, "ledger.py priority.py seeds.json trained.tsv"),
        (
            HERE,
            "build.py slice.rs front.py policy.py review.py test_veto.py protocol.md",
        ),
    ):
        for name in names.split():
            yield (folder / name).relative_to(ROOT).as_posix()


def register(path, work, seeds, pending):
    if work:
        path.mkdir(exist_ok=True, parents=True)
        require(not any(path.iterdir()), "nonempty records")
        names = sorted(
            {n for n in ledger.sources(work) if (ROOT / n).parent != OLD}
            | set(dependencies())
        )
        binary = digest((work / "slice").read_bytes())
        salts = (
            json.loads(seeds.read_bytes())
            if seeds
            else {p: secrets.token_hex(32) for p in BLIND}
        )
    else:
        expected = set(FILES) - (
            {"a.txt.gz", "b.txt.gz", "replay.tsv"} if pending else set()
        )
        require(
            {f.name for f in path.iterdir()} == expected
            and all(f.is_file() and not f.is_symlink() for f in path.iterdir()),
            "record inventory",
        )
        names = [
            line.split("  ", 1)[1]
            for line in (path / "source.sha256").read_text().splitlines()
        ]
        binary = json.loads((path / "registration.json").read_bytes())["worker"]
        salts = json.loads((path / "seeds.json").read_bytes())
    require(
        len(names) == len(set(names))
        and all((ROOT / n).resolve().is_relative_to(ROOT) for n in names)
        and set(dependencies()) <= set(names),
        "source paths",
    )
    require(
        len(binary) == 64 and bytes.fromhex(binary).hex() == binary, "worker digest"
    )
    source = hashes(ROOT, names)
    fit = distinct(salts)
    config = {
        "worker": binary,
        "source": digest(source.encode()),
        "model": stage.MODEL,
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "salts": {p: digest(s.encode()) for p, s in salts.items()},
    }
    for file, content in (
        ("source.sha256", source),
        ("registration.json", as_json(config)),
        ("seeds.json", as_json(salts)),
    ):
        emit(path / file, content, bool(work))
    if work:
        result = subprocess.check_output(
            [stage.executable(path, work)], input=f"fit {fit}\n".encode()
        )
        emit(path / "fit.txt", result.decode("ascii"), True)
    weights = jobs.model(path, fit)[0]
    require(digest((weights + "\n").encode()) == stage.MODEL, "changed fit")
    return salts, weights


def ranks():
    with (OLD / "trained.tsv").open() as f:
        table = {
            (
                int(r["stage"]),
                int(r["bin"]),
                priority.SIZES.index(int(r["pairs"])),
            ): Fraction(int(r["numerator"]), int(r["denominator"]))
            for r in csv.DictReader(f, delimiter="\t")
        }
    ix = {x: i for i, x in enumerate(sorted(set(table.values())))}
    return {k: ix[x] for k, x in table.items()}


def tight(x):
    value = sum(
        math.prod(
            (64 + k * (4 * (j % 3 - j // 3) + 1)) ** n for j, n in enumerate(x.counts)
        )
        for k in (1, 2, 4, 8)
    )
    return value >= (2560 << (6 * x.n))


class Change(NamedTuple):
    slot: int
    keep: bool
    job: tuple


class Pool(NamedTuple):
    hist: tuple
    changes: list
    charge: priority.Charge


def read(stream, identity, seen, cost, verify):
    line = next(stream)
    if verify:
        valid = check_game(line, identity, seen, cost)
    else:
        fields = line.split()
        require(fields[:2] == ["G", str(identity)], "opening order")
        legal = int(fields[6])
        valid = {k for k in range(64) if legal >> k & 1}
    first, gap = prefix(next(stream), 32, 32, valid)
    last = first
    if not first.solved:
        last, _ = prefix(next(stream), 32, 48, valid)
        require(
            0 < last.visits - first.visits
            and 0 <= last.rows - first.rows <= last.visits - first.visits,
            "search extension",
        )
        cost.update(search_ns=first.ns, model_ns=first.model_ns)
    cost.update(
        visits=last.visits,
        rows=last.rows,
        search_ns=last.ns,
        model_ns=last.model_ns,
        solved=last.solved,
        proposals=int(first.move != last.move),
    )
    checks = games(stream, 0, cost) if first.move != last.move else ()
    return (first.move, last.move), (gap, checks)


def load(path, salt, p, seen, cost, verify=False):
    table = ranks()
    with gzip.open(path / f"{p}.front.gz", "rt", encoding="ascii") as stream:
        for i in range(SIZE):
            openings = [words(salt, i, j)[0] for j in range(8)]
            pairs, paths = zip(
                *(read(stream, x, seen, cost, verify) for x in openings), strict=True
            )
            start = now()
            charge = priority.play(paths, "evidence", 16384, table)
            cost.update(schedule_ns=now() - start)
            require(charge.moves == min(16384, priority.demand(paths)), "initial cap")
            accepted = []
            for j in range(8):
                if charge.mask >> j & 1:
                    checks = paths[j][1]
                    keep = tight(checks[priority.close(checks)])
                    accepted.append(
                        Change(
                            j, keep, (openings[j], *pairs[j], *words(salt, i, j, 3, 13))
                        )
                    )
            yield Pool(words(salt, i, 8), accepted, charge)
        require(next(stream, None) is None, "extra front row")


def line(row):
    return " ".join(map(str, row)) + "\n"


def run(path, work, inputs, workers, front):
    worker = stage.executable(path, work)
    require(workers in (1, 2), "workers")

    def task(key):
        data = subprocess.check_output([worker], input=inputs[key])
        return gzip.compress(data, compresslevel=2, mtime=0)

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(task, sorted(inputs)))
    for k, p in enumerate(BLIND):
        name = f"{p}.front.gz" if front else f"{p}.txt.gz"
        with (path / name).open("xb") as output:
            output.write(b"".join(results[2 * k : 2 * k + 2]))


def collect(path, work, salts, weights, workers):
    jobs = {}
    for p in BLIND:
        for half in range(2):
            indices = range(SIZE * half // 2, SIZE * (half + 1) // 2)
            jobs[f"{p}{half}"] = (
                weights
                + "\n"
                + "".join(
                    line(words(salts[p], i, j)) for i in indices for j in range(8)
                )
            ).encode()
    run(path, work, jobs, workers, True)


def requests(pools):
    for pool in pools:
        if pool.changes:
            yield line(pool.hist[:2])
            for change in pool.changes:
                yield line(change.job)


def freeze(path, pools, create):
    data = {}
    for p in BLIND:
        for half in range(2):
            chunk = pools[p][SIZE * half // 2 : SIZE * (half + 1) // 2]
            data[f"{p}{half}.in"] = (ZERO + "".join(requests(chunk))).encode()
    files = ("registration.json", "fit.txt", "a.front.gz", "b.front.gz")
    locked = {f: digest((path / f).read_bytes()) for f in files}
    locked.update({f: digest(b) for f, b in data.items()})
    emit(path / "frozen.json", as_json(locked), create)
    return data


def export(path, work, inputs, bundle):
    content = {"veto": stage.executable(path, work).read_bytes(), **inputs}
    content["SHA256SUMS"] = "".join(
        f"{digest(b)}  {n}\n" for n, b in content.items()
    ).encode()
    with tarfile.open(bundle, "x:gz", compresslevel=2) as tar:
        for name, data in content.items():
            info = tarfile.TarInfo(name)
            info.mode = 0o700 if name == "veto" else 0o600
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
