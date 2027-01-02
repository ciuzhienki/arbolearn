"""Regenerate the old training labels and reserve new streams for all blind audits."""

import gzip
import json
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
SLICE = HERE.parent / "slice"
sys.path.insert(0, str(SLICE))

import stage
from frames import AUDIT, Sample, check_game, games, prefix, status, total
from jobs import BLIND, as_json, digest, emit, hashes, require, seed
from stage import OLD, ROOT, jobs

sys.path.insert(0, str(HERE))

LAWS = ("uniform", "edge", "interior")
PANELS = ("train", "tune", *BLIND)
SIZE = {"train": 2560, "tune": 2048, "a": 4096, "b": 4096}
META = (
    "source.sha256",
    "registration.json",
    "seeds.json",
    "trained.tsv",
    "selected.tsv",
    "frozen.json",
)
FILES = (*META, "fit.txt", "replay.tsv", *(f"{p}.txt.gz" for p in PANELS))


def old():
    return json.loads((OLD / "seeds.json").read_bytes())


def blocks(p, salts):
    if p in BLIND:
        for i in range(SIZE[p]):
            yield [
                tuple(seed(f"evidence:{salts[p]}:{i}:{slot}:{k}") for k in range(6))
                for slot in range(8)
            ]
    else:
        origin = old()
        for key in ("dev", "validation", "a") if p == "train" else ("b",):
            for group in jobs.blocks(origin[key], jobs.PANELS[key]):
                yield [row[:4] for row in group]


def distinct(salts):
    require(set(salts) == set(BLIND) and len(set(salts.values())) == 2, "salts")
    seen = set(jobs.previous())
    origin = old()
    fit = seed("fit:" + origin["fit"])
    seen.add(fit)
    for p, n in jobs.PANELS.items():
        seen.update(
            v for group in jobs.blocks(origin[p], n) for row in group for v in row[:8]
        )
    earlier = json.loads((SLICE / "seeds.json").read_bytes())
    for p in stage.SIZE:
        seen.update(
            v for group in stage.blocks(p, earlier[p]) for row in group for v in row[:6]
        )
    for p in BLIND:
        require(
            len(salts[p]) == 64 and bytes.fromhex(salts[p]).hex() == salts[p],
            "salt format",
        )
        for block in blocks(p, salts):
            for row in block:
                for v in row:
                    require(v >= 2**32 and v not in seen, "repeated stream")
                    seen.add(v)
    return fit


def sources(work):
    names = [n for n in stage.inputs(work) if (ROOT / n).parent != SLICE]
    for folder, files in (
        (SLICE, "stage.py compile.py seeds.json"),
        (HERE, "build.py protocol.md ledger.py priority.py review.py test_evidence.py"),
    ):
        names.extend(
            (folder / name).relative_to(ROOT).as_posix() for name in files.split()
        )
    return names


def register(path, work, seeds):
    if work:
        path.mkdir(exist_ok=True, parents=True)
        require(not any(path.iterdir()), "records already exist")
        names = sources(work)
        binary = digest((work / "slice").read_bytes())
        salts = (
            json.loads(seeds.read_bytes())
            if seeds
            else {p: secrets.token_hex(32) for p in BLIND}
        )
    else:
        require(
            {f.name for f in path.iterdir()} == set(FILES)
            and all(f.is_file() and not f.is_symlink() for f in path.iterdir()),
            "record inventory",
        )
        names = [
            x.split("  ", 1)[1]
            for x in (path / "source.sha256").read_text().splitlines()
        ]
        binary = json.loads((path / "registration.json").read_bytes())["worker"]
        salts = json.loads((path / "seeds.json").read_bytes())
    require(
        len(names) == len(set(names))
        and all((ROOT / n).resolve().is_relative_to(ROOT) for n in names),
        "source paths",
    )
    require(
        all(
            p.relative_to(ROOT).as_posix() in names
            for p in (
                HERE / "slice.rs",
                SLICE / "compile.py",
                OLD / "verify.rs",
                OLD / "model.rs",
            )
        ),
        "missing worker source",
    )
    require(
        len(binary) == 64 and bytes.fromhex(binary).hex() == binary, "worker digest"
    )
    inventory = hashes(ROOT, names)
    model_seed = distinct(salts)
    registration = {
        "worker": binary,
        "source": digest(inventory.encode()),
        "model": stage.MODEL,
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "salts": {p: digest(s.encode()) for p, s in salts.items()},
    }
    for file, content in (
        ("source.sha256", inventory),
        ("registration.json", as_json(registration)),
        ("seeds.json", as_json(salts)),
    ):
        emit(path / file, content, bool(work))
    if work:
        fit = subprocess.check_output(
            [stage.executable(path, work)], input=f"fit {model_seed}\n".encode()
        )
        emit(path / "fit.txt", fit.decode("ascii"), True)
    weights = jobs.model(path, model_seed)[0]
    require(digest((weights + "\n").encode()) == stage.MODEL, "changed fit")
    return salts, weights


def collect(path, work, weights, salts, p, workers):
    binary = stage.executable(path, work)
    require(workers in (1, 2), "worker count")
    lines = [
        " ".join(map(str, row)) + "\n" for group in blocks(p, salts) for row in group
    ]

    def run(i):
        left, right = (len(lines) * k // workers for k in (i, i + 1))
        payload = (weights + "\n" + "".join(lines[left:right])).encode()
        return subprocess.check_output([binary], input=payload)

    with ThreadPoolExecutor(workers) as pool:
        result = b"".join(pool.map(run, range(workers)))
    with (path / f"{p}.txt.gz").open("xb") as out:
        out.write(gzip.compress(result, compresslevel=3, mtime=0))


def lock(path, table, chosen, create):
    emit(path / "trained.tsv", table, create)
    emit(path / "selected.tsv", chosen, create)
    names = (
        "registration.json",
        "fit.txt",
        "train.txt.gz",
        "tune.txt.gz",
        "trained.tsv",
        "selected.tsv",
    )
    emit(
        path / "frozen.json",
        as_json({n: digest((path / n).read_bytes()) for n in names}),
        create,
    )


class Audit(NamedTuple):
    first: Sample
    last: Sample


class Game(NamedTuple):
    base: int
    move: int
    gap: int
    checks: tuple
    audits: tuple


def audit(stream, law, blind, cost):
    counts = [0] * 9
    prior = moves = ns = 0
    for n in AUDIT:
        tag, *parts = next(stream).split()
        kind, end, steps, elapsed, *hist = map(int, parts)
        require(tag == "V" and kind == law + 1 and end == n, "audit order")
        require(
            len(hist) == 9 and min(hist) >= 0 and sum(hist) == n - prior,
            "paired counts",
        )
        require(
            6 * (n - prior) <= steps <= 100 * (n - prior) and elapsed > 0, "audit work"
        )
        moves += steps
        ns += elapsed
        counts = [a + b for a, b in zip(counts, hist, strict=True)]
        row = Sample(n, moves, ns, tuple(counts), status(total(counts), n))
        if not prior:
            first = row
        prior = n
        if not blind or row.severity:
            break
    label = LAWS[law]
    cost.update({label + "_pairs": prior, label + "_moves": moves, label + "_ns": ns})
    return Audit(first, row)


def read(stream, valid, blind, cost):
    line = next(stream)
    base, gap = prefix(line, 32, 32, valid)
    visits = [tuple(map(int, z.split(":"))) for z in line.split()[9:]]
    observed = {m for m, n, _ in visits if n}
    missing = base.move not in observed or len(observed) < 2
    cost.update(missing=int(missing), tied=int(gap == 0 and not missing))
    last = base
    if not base.solved:
        t, _ = prefix(next(stream), 32, 48, valid)
        require(
            0 < t.visits - base.visits
            and 0 <= t.rows - base.rows <= t.visits - base.visits,
            "extension",
        )
        last = t._replace(ns=t.ns + base.ns, model_ns=t.model_ns + base.model_ns)
    cost.update(
        visits=last.visits,
        rows=last.rows,
        search_ns=last.ns,
        model_ns=last.model_ns,
        solved=last.solved,
    )
    if base.move == last.move:
        return Game(base.move, last.move, gap, (), ())
    cost.update(proposals=1)
    checks = games(stream, 0, cost)
    return Game(
        base.move,
        last.move,
        gap,
        checks,
        tuple(audit(stream, i, blind, cost) for i in range(3 if blind else 1)),
    )


def load(path, salts, p, seen, cost):
    count = 0
    with gzip.open(path / f"{p}.txt.gz", "rt", encoding="ascii") as stream:
        for batch in blocks(p, salts):
            pool = []
            for job in batch:
                valid = check_game(next(stream), job[0], seen, cost)
                pool.append(read(stream, valid, p in BLIND, cost))
            require(len(pool) == 8, "pool size")
            count += 1
            yield pool
        require(count == SIZE[p] and next(stream, None) is None, "panel length")
