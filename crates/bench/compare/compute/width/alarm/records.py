"""Bind local streams to the sources and replay complete claimed alarm records."""

import gzip
import hashlib
import json
import secrets
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from build import HERE, ROOT, digest, hashes

PANELS = {"tune": 2048, "a": 4096, "b": 4096}
GAMES = ("othello", "hex")
RULES = (
    "plain",
    "other",
    "rim",
    "neighbors",
    "near",
    "local",
    "weak",
    "inside",
    "diagonal",
    "pressure",
)
META = (
    "registration.json",
    "source.sha256",
    "seeds.json",
    "selected.tsv",
    "frozen.json",
)
FILES = (*META, *(f"{p}.txt.gz" for p in PANELS), "clocks.json")
SOURCES = (
    "build.py",
    "records.py",
    "review.py",
    "audit.py",
    "test_alarm.py",
    "protocol.md",
    "detector.rs",
    "alarm.rs",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def emit(file, text, create):
    if create:
        with file.open("x", encoding="ascii") as out:
            out.write(text)
    else:
        require(file.read_bytes() == text.encode("ascii"), file.name)


def formatted(obj):
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def stream(salt, game, index):
    key = f"alarm:{salt}:{game}:{index}:"
    return tuple(
        int.from_bytes(hashlib.sha256((key + tag).encode()).digest()[:8], "big")
        for tag in ("seat", "onset", "tape")
    )


def distinct(salts):
    seen = set()
    require(set(salts) == set(PANELS) and len(set(salts.values())) == 3, "salts")
    for panel, salt in salts.items():
        require(len(salt) == 64 and bytes.fromhex(salt).hex() == salt, "salt format")
        for game in range(2):
            for i in range(PANELS[panel]):
                for seed in stream(salt, game, i):
                    require(
                        2**33 <= seed < 2**64 and seed not in seen,
                        "pilot or stream overlap",
                    )
                    seen.add(seed)


def register(path, work, seeds):
    if work:
        path.mkdir(parents=True, exist_ok=True)
        require(not any(path.iterdir()), "nonempty records")
        salts = (
            json.loads(seeds.read_bytes())
            if seeds
            else {p: secrets.token_hex(32) for p in PANELS}
        )
        binary = digest((work / "alarm").read_bytes())
        compiled = work / "compiled.sha256"
        names = {row.split("  ", 1)[1] for row in compiled.read_text().splitlines()[1:]}
        require(
            all((ROOT / n).resolve().is_relative_to(ROOT) for n in names), "build paths"
        )
        emit(compiled, hashes(work, ["alarm"]) + hashes(ROOT, names), False)
        names.update((HERE / f).relative_to(ROOT).as_posix() for f in SOURCES)
    else:
        require(
            {f.name for f in path.iterdir()} == set(FILES)
            and all(f.is_file() and not f.is_symlink() for f in path.iterdir()),
            "record inventory",
        )
        salts = json.loads((path / "seeds.json").read_bytes())
        binary = json.loads((path / "registration.json").read_bytes())["worker"]
        names = {
            line.split("  ", 1)[1]
            for line in (path / "source.sha256").read_text().splitlines()
        }
    require(
        all((ROOT / n).resolve().is_relative_to(ROOT) for n in names), "source paths"
    )
    required = {
        "src/_testing/hex.rs",
        "crates/bench/compare/src/othello/board.rs",
        "src/rng.rs",
        "Cargo.lock",
        "Cargo.toml",
    }
    required.update((HERE / f).relative_to(ROOT).as_posix() for f in SOURCES)
    require(required <= names, "source inventory")
    distinct(salts)
    source = hashes(ROOT, names)
    require(
        len(binary) == 64 and bytes.fromhex(binary).hex() == binary, "worker digest"
    )
    config = {
        "source": digest(source.encode()),
        "worker": binary,
        "salts": {p: digest(s.encode()) for p, s in salts.items()},
    }
    for file, text in (
        ("registration.json", formatted(config)),
        ("source.sha256", source),
        ("seeds.json", formatted(salts)),
    ):
        emit(path / file, text, bool(work))
    return salts


def lock(path, selected, create):
    emit(path / "selected.tsv", selected, create)
    files = ("registration.json", "tune.txt.gz", "selected.tsv")
    emit(
        path / "frozen.json",
        formatted({n: digest((path / n).read_bytes()) for n in files}),
        create,
    )


def groups(salt, panel, game):
    cases = range(2, 8) if panel == "tune" else range(10)
    for i in range(PANELS[panel]):
        seat, onset, seed = stream(salt, game, i)
        yield [(game, i, k, seat % 2, onset % 9, seed) for k in cases]


def collect(path, work, salts, panel, workers):
    program = work / "alarm"
    require(
        digest(program.read_bytes())
        == json.loads((path / "registration.json").read_bytes())["worker"],
        "changed executable",
    )

    if panel != "tune":
        lock(path, (path / "selected.tsv").read_text(), False)

    def run(game):
        payload = "".join(
            " ".join(map(str, job)) + "\n"
            for batch in groups(salts[panel], panel, game)
            for job in batch
        )
        raw = subprocess.check_output([program], input=payload.encode("ascii"))
        return gzip.compress(raw, compresslevel=3, mtime=0)

    require(workers in (1, 2), "workers")
    begin = time.perf_counter_ns()
    with ThreadPoolExecutor(workers) as pool:
        data = b"".join(pool.map(run, range(2)))
    with (path / f"{panel}.txt.gz").open("xb") as f:
        f.write(data)
    return time.perf_counter_ns() - begin


class Episode(NamedTuple):
    path: bytes
    steps: tuple
    sizes: tuple
    alarms: bytes
    elapsed: int
    prepare: int
    update: int
    clocks: tuple

    def effort(self, detector):
        stop = self.alarms[detector] or len(self.sizes)
        begin = detector if detector < 9 else 0
        visits = sum(self.sizes[begin:stop])
        end = self.steps[stop - 1] + 1 if self.alarms[detector] else len(self.path)
        return (
            end,
            stop,
            0 if detector == 10 else 4 * visits,
            stop if detector == 10 else 0,
            max(stop - begin, 0) * (1 if detector == 10 else 16),
            self.clocks[detector],
        )


def parse(line, job):
    tokens = line.split()
    require(len(tokens) == 23 and tuple(map(int, tokens[:6])) == job, "row key")
    ns, prep, update = map(int, tokens[6:9])
    path = bytes.fromhex(tokens[9])
    pairs = bytes.fromhex(tokens[10]) if tokens[10] != "-" else b""
    alarms = bytes.fromhex(tokens[11])
    steps, sizes = tuple(pairs[::2]), tuple(pairs[1::2])
    require(0 <= prep and 0 <= update and 0 < ns and ns >= prep + update, "clock")
    require(0 < len(path) <= 124 and max(path) <= 64 - job[0], "action")
    require(
        len(steps) == len(sizes) <= 24 and tuple(sorted(set(steps))) == steps,
        "opportunities",
    )
    require(
        all(t < len(path) and t % 2 == job[3] and path[t] < 64 for t in steps), "side"
    )
    require(all(2 <= s <= 64 for s in sizes), "legal counts")
    require(
        len(alarms) == 11
        and all(
            a == 0 or (i if i < 9 else 0) < a <= len(sizes)
            for i, a in enumerate(alarms)
        ),
        "alarm",
    )
    require(len(steps) < 24 or steps[-1] + 1 == len(path), "endpoint")
    clocks = tuple(map(int, tokens[12:]))
    require(min(clocks) >= 0, "standalone clocks")
    return Episode(path, steps, sizes, alarms, ns, prep, update, clocks)


def read(path, salts, panel):
    with gzip.open(path / f"{panel}.txt.gz", "rt", encoding="ascii") as f:
        for game in range(2):
            for group in groups(salts[panel], panel, game):
                rows = [parse(next(f), j) for j in group]
                _, i, _, _, c, _ = group[0]
                end = (
                    (
                        rows[0].steps[c - 1] + 1
                        if len(rows[0].steps) >= c
                        else len(rows[0].path)
                    )
                    if c
                    else 0
                )
                require(
                    all(r.path[:end] == rows[0].path[:end] for r in rows),
                    "prefix disagreement",
                )
                yield game, i, c, dict(zip((j[2] for j in group), rows, strict=True))
        require(next(f, None) is None, "trailing row")
