"""Commit five streams and preserve the timed records for independent replay."""

import gzip
import json
import math
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
ROOT = HERE.parents[5]
sys.path[1:1] = [str(WIDTH / "recycle"), str(WIDTH), str(WIDTH / "benefit")]

import streams as prior
from streams import as_json, digest, emit, hashes, require

sys.path.insert(0, str(HERE))

PANELS = {"dev": 256, "validation": 256, "a": 2048, "b": 2048}
BLIND = ("a", "b")
META = (
    "source.sha256",
    "registration.json",
    "seeds.json",
    "selected.tsv",
    "frozen.json",
)
FILES = (*META, "fit.txt", "replay.tsv", *(f"{key}.txt.gz" for key in PANELS))


def seed(s):
    return int(digest(s.encode())[:16], 16)


def blocks(salt, n):
    for pool in range(n):
        key = f"verify:{salt}:{pool}"
        first = seed(key + ":order") % 2
        yield [
            (*[seed(f"{key}:{slot}:{j}") for j in range(8)], (slot + first) % 2)
            for slot in range(8)
        ]


def previous():
    """Enumerate the board, search and leaf streams of the four earlier studies."""
    proof = prior.previous
    rec = proof.records
    old = json.loads((rec.HERE / "seeds.json").read_bytes())
    for panel, layout in rec.PANELS.items():
        for job, rank in rec.jobs(old[panel], layout, (0, 0)):
            yield from (*job[1:4], rank)
    old = json.loads((proof.design.HERE / "seeds.json").read_bytes())
    for *_, jobs in proof.design.blocks(old):
        for job in jobs:
            yield from job[1:4]
    for study in (proof, prior):
        old = json.loads((study.HERE / "seeds.json").read_bytes())
        for p, salt in old.items():
            for *_, jobs in study.blocks(p, salt):
                for job in jobs:
                    yield from job[1:4]


def distinct(salts):
    require(
        set(salts) == {"fit", *PANELS} and len(set(salts.values())) == 5, "salt set"
    )
    for x in salts.values():
        require(len(x) == 64 and bytes.fromhex(x).hex() == x, "salt")
    seen = set(previous())
    fit = seed("fit:" + salts["fit"])
    require(fit >= 2**32 and fit not in seen, "training stream")
    seen.add(fit)
    for panel, n in PANELS.items():
        for pool in blocks(salts[panel], n):
            for job in pool:
                for key in job[:8]:
                    require(key >= 2**32 and key not in seen, "duplicate stream")
                    seen.add(key)
    return fit


def inputs(work):
    names = (work / "rust.txt").read_text().splitlines()
    emit(
        work / "compiled.sha256",
        hashes(work, ["verify"]) + hashes(ROOT, names),
        False,
    )
    names += [
        "Cargo.toml",
        "Cargo.lock",
        "crates/bench/Cargo.toml",
        "crates/envs/Cargo.toml",
        "crates/validation/Cargo.toml",
        "crates/bench/compare/src/othello/checks.rs",
        "crates/bench/compare/src/othello/solver_tests.rs",
    ]
    shared = (
        "audit.py",
        "inference.py",
        "measure.py",
        "oracle.py",
        "plan.py",
        "benefit/evidence.py",
        "benefit/run.py",
        "endgame/records.py",
        "endgame/registration.py",
        "endgame/seeds.json",
        "schedule/design.py",
        "schedule/seeds.json",
        "proofs/build.py",
        "proofs/frozen.py",
        "proofs/seeds.json",
        "recycle/build.py",
        "recycle/streams.py",
        "recycle/seeds.json",
    )
    names.extend((WIDTH / f).relative_to(ROOT).as_posix() for f in shared)
    names.extend(
        (HERE / f).relative_to(ROOT).as_posix()
        for f in (
            "protocol.md",
            "compile.py",
            "jobs.py",
            "frames.py",
            "actions.py",
            "review.py",
            "test_verify.py",
        )
    )
    return names


def register(path, work=None, seeds=None, pending=False):
    create = bool(work)
    if create:
        path.mkdir(exist_ok=True, parents=True)
        require(not any(path.iterdir()), "nonempty records directory")
        salts = (
            json.loads(seeds.read_bytes())
            if seeds
            else {k: secrets.token_hex(32) for k in ("fit", *PANELS)}
        )
        names = inputs(work)
        worker = digest((work / "verify").read_bytes())
    else:
        expected = set(FILES) - (
            {"a.txt.gz", "b.txt.gz", "replay.tsv"} if pending else set()
        )
        require({x.name for x in path.iterdir()} == expected, "record inventory")
        require(
            all((path / n).is_file() and not (path / n).is_symlink() for n in expected),
            "record type",
        )
        salts = json.loads((path / "seeds.json").read_bytes())
        names = [
            x.split("  ", 1)[1]
            for x in (path / "source.sha256").read_text().splitlines()
        ]
        worker = json.loads((path / "registration.json").read_bytes())["worker"]
    require(
        len(worker) == 64 and bytes.fromhex(worker).hex() == worker, "worker digest"
    )
    require(
        len(set(names)) == len(names)
        and all((ROOT / n).resolve().is_relative_to(ROOT) for n in names),
        "source paths",
    )
    require(
        all(
            (HERE / name).relative_to(ROOT).as_posix() in names
            for name in ("model.rs", "verify.rs")
        ),
        "missing worker source",
    )
    fit = distinct(salts)
    source = hashes(ROOT, names)
    registration = {
        "source": digest(source.encode()),
        "worker": worker,
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "salts": {k: digest(s.encode()) for k, s in salts.items()},
    }
    for name, content in (
        ("source.sha256", source),
        ("registration.json", as_json(registration)),
        ("seeds.json", as_json(salts)),
    ):
        emit(path / name, content, create)
    if create:
        fit_worker(path, work, fit)
    return salts, model(path, fit)


def checked_worker(path, work):
    worker = work / "verify"
    require(
        digest(worker.read_bytes())
        == json.loads((path / "registration.json").read_bytes())["worker"],
        "changed worker",
    )
    return worker


def fit_worker(path, work, fit):
    result = subprocess.check_output(
        [checked_worker(path, work)], input=f"fit {fit}\n".encode()
    )
    emit(path / "fit.txt", result.decode("ascii"), True)


def model(path, fit):
    lines = (path / "fit.txt").read_text().splitlines()
    start, moves, ns = map(int, lines[0].split())
    require(start == fit and moves > 0 and ns > 0, "fit work")
    coef = list(map(float, lines[1].split()))
    gram = [list(map(float, row.split())) for row in lines[2:]]
    require(
        len(coef) == len(gram) == 16 and all(len(row) == 17 for row in gram),
        "fit shape",
    )
    require(gram[0][0] == 131072 + 8, "training size")
    for i, row in enumerate(gram):
        require(
            row[i] >= 8 and all(row[j] == gram[j][i] for j in range(16)),
            "normal equations",
        )
        require(
            abs(math.fsum(a * b for a, b in zip(coef, row[:16], strict=True)) - row[16])
            < 1e-7,
            "bad fit",
        )
    return lines[1], moves, ns


def collect(path, work, weights, salt, panel, workers):
    worker = checked_worker(path, work)
    jobs = [
        " ".join(map(str, j)) + "\n"
        for batch in blocks(salt, PANELS[panel])
        for j in batch
    ]

    def run(i):
        a, b = (len(jobs) * k // workers for k in (i, i + 1))
        data = weights + "\n" + "".join(jobs[a:b])
        return subprocess.check_output([worker], input=data.encode())

    require(1 <= workers <= 2, "worker count")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        data = b"".join(pool.map(run, range(workers)))
    with (path / f"{panel}.txt.gz").open("xb") as f:
        f.write(gzip.compress(data, compresslevel=3, mtime=0))


def lock(path, selection, create):
    emit(path / "selected.tsv", selection, create)
    files = (
        "registration.json",
        "fit.txt",
        "dev.txt.gz",
        "validation.txt.gz",
        "selected.tsv",
    )
    emit(
        path / "frozen.json",
        as_json({name: digest((path / name).read_bytes()) for name in files}),
        create,
    )


def parts(weights, salts):
    for panel in BLIND:
        rows = [
            " ".join(map(str, job)) + "\n"
            for pool in blocks(salts[panel], PANELS[panel])
            for job in pool
        ]
        for i in range(2):
            half = len(rows) // 2
            yield (
                f"{panel}{i}",
                (weights + "\n" + "".join(rows[i * half : (i + 1) * half])).encode(),
            )


def export(path, work, weights, salts, bundle):
    """Send only the executable and derived job rows to a separate CPU worker."""
    import io
    import tarfile

    content = {"verify": checked_worker(path, work).read_bytes()}
    for name, data in parts(weights, salts):
        content[name + ".in"] = data
    content["SHA256SUMS"] = "".join(
        f"{digest(data)}  {name}\n" for name, data in content.items()
    ).encode()
    with tarfile.open(bundle, "x:gz") as tar:
        for name, data in content.items():
            info = tarfile.TarInfo(name)
            info.mode = 0o700 if name == "verify" else 0o600
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def receive(path, folder):
    names = [f"{panel}{i}.gz" for panel in BLIND for i in range(2)]
    require(
        {p.name for p in folder.iterdir()} == {"results.sha256", *names},
        "result inventory",
    )
    emit(folder / "results.sha256", hashes(folder, names), False)
    for panel in BLIND:
        output = path / f"{panel}.txt.gz"
        with output.open("xb") as stream:
            for i in range(2):
                stream.write((folder / f"{panel}{i}.gz").read_bytes())
