"""Keep the same model and commit only fresh midgame streams."""

import gzip
import io
import json
import secrets
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "verify"
ROOT = HERE.parents[5]
sys.path.insert(0, str(OLD))

import jobs
from jobs import BLIND, FILES, as_json, digest, emit, hashes, require, seed

sys.path.insert(0, str(HERE))

SIZE = {"dev": 256, "validation": 256, "a": 8192, "b": 8192}
DIRECT = 1024
MODEL = "791f9690401d7ce5f0bb17f503190b6e32e4aeb0740ac57c44652d6ea646e8f0"


def blocks(panel, salt):
    for i in range(SIZE[panel]):
        direct = int(panel in BLIND and i % 8 == 0 and i // 8 < DIRECT)
        yield [
            (*(seed(f"slice:{salt}:{i}:{slot}:{j}") for j in range(6)), direct)
            for slot in range(8)
        ]


def distinct(salts):
    require(set(salts) == set(SIZE) and len(set(salts.values())) == 4, "panel salts")
    old = json.loads((OLD / "seeds.json").read_bytes())
    fit = seed("fit:" + old["fit"])
    seen = set(jobs.previous())
    seen.add(fit)
    for p, n in jobs.PANELS.items():
        seen.update(
            v for pool in jobs.blocks(old[p], n) for job in pool for v in job[:8]
        )
    for p, salt in salts.items():
        require(len(salt) == 64 and bytes.fromhex(salt).hex() == salt, "salt")
        for batch in blocks(p, salt):
            for job in batch:
                for k in job[:6]:
                    require(k >= 2**32 and k not in seen, "overlapping seed")
                    seen.add(k)
    return fit


def inputs(work):
    names = (work / "rust.txt").read_text().splitlines()
    emit(work / "compiled.sha256", hashes(work, ["slice"]) + hashes(ROOT, names), False)
    for line in (OLD / "source.sha256").read_text().splitlines():
        _, n = line.split("  ", 1)
        if (ROOT / n).parent != OLD and n not in names:
            names.append(n)
    for folder, files in (
        (OLD, "jobs.py actions.py frames.py source.sha256 seeds.json"),
        (HERE, "compile.py stage.py protocol.md scheduler.py review.py test_slice.py"),
    ):
        names.extend(
            (folder / name).relative_to(ROOT).as_posix() for name in files.split()
        )
    return names


def executable(path, work):
    worker = work / "slice"
    require(
        digest(worker.read_bytes())
        == json.loads((path / "registration.json").read_bytes())["worker"],
        "changed worker",
    )
    return worker


def register(path, work, seeds, pending):
    if work:
        path.mkdir(parents=True, exist_ok=True)
        require(not any(path.iterdir()), "nonempty records")
        names = inputs(work)
        worker = digest((work / "slice").read_bytes())
        salts = (
            json.loads(seeds.read_bytes())
            if seeds
            else {k: secrets.token_hex(32) for k in SIZE}
        )
    else:
        expected = set(FILES) - (
            {"a.txt.gz", "b.txt.gz", "replay.tsv"} if pending else set()
        )
        require(
            {p.name for p in path.iterdir()} == expected
            and all(p.is_file() and not p.is_symlink() for p in path.iterdir()),
            "record inventory",
        )
        names = [
            line.split("  ", 1)[1]
            for line in (path / "source.sha256").read_text().splitlines()
        ]
        worker = json.loads((path / "registration.json").read_bytes())["worker"]
        salts = json.loads((path / "seeds.json").read_bytes())
    require(len(worker) == 64 and bytes.fromhex(worker).hex() == worker, "worker")
    require(
        len(set(names)) == len(names)
        and all((ROOT / n).resolve().is_relative_to(ROOT) for n in names),
        "source paths",
    )
    require(
        all(
            (p.relative_to(ROOT).as_posix() in names)
            for p in (HERE / "slice.rs", OLD / "model.rs", OLD / "verify.rs")
        ),
        "worker inputs",
    )
    source = hashes(ROOT, names)
    fit = distinct(salts)
    reg = {
        "source": digest(source.encode()),
        "worker": worker,
        "model": MODEL,
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "salts": {k: digest(s.encode()) for k, s in salts.items()},
    }
    for key, data in (
        ("source.sha256", source),
        ("registration.json", as_json(reg)),
        ("seeds.json", as_json(salts)),
    ):
        emit(path / key, data, bool(work))
    if work:
        result = subprocess.check_output(
            [executable(path, work)], input=f"fit {fit}\n".encode()
        )
        emit(path / "fit.txt", result.decode("ascii"), True)
    weights = jobs.model(path, fit)[0]
    require(digest((weights + "\n").encode()) == MODEL, "changed fit")
    return salts, weights


def parts(weights, salts, panel, workers):
    batch = [
        " ".join(map(str, j)) + "\n"
        for pool in blocks(panel, salts[panel])
        for j in pool
    ]
    return [
        (
            weights
            + "\n"
            + "".join(
                batch[len(batch) * i // workers : len(batch) * (i + 1) // workers]
            )
        ).encode()
        for i in range(workers)
    ]


def collect(path, work, weights, salts, p, workers):
    worker = executable(path, work)
    require(workers in (1, 2), "worker count")

    def run(payload):
        return subprocess.check_output([worker], input=payload)

    with ThreadPoolExecutor(max_workers=workers) as threads:
        result = b"".join(threads.map(run, parts(weights, salts, p, workers)))
    with (path / f"{p}.txt.gz").open("xb") as f:
        f.write(gzip.compress(result, compresslevel=3, mtime=0))


def export(path, work, weights, salts, bundle):
    content = {"slice": executable(path, work).read_bytes()}
    for p in BLIND:
        for i, part in enumerate(parts(weights, salts, p, 2)):
            content[f"{p}{i}.in"] = part
    content["SHA256SUMS"] = "".join(
        f"{digest(a)}  {n}\n" for n, a in content.items()
    ).encode()
    with tarfile.open(bundle, "x:gz", compresslevel=2) as tar:
        for n, data in content.items():
            info = tarfile.TarInfo(n)
            info.mode = 0o700 if n == "slice" else 0o600
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
