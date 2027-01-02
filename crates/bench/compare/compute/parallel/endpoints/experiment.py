"""Prepare the frozen one-step inputs and run a matched CPU pair."""

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
NEURAL = HERE.parent / "neural" / "records" / "stations.f32"
GO = HERE.parent / "conditioning" / "records"
WEIGHT = "58f985dab57f0dfba0292f2262b820323d9d66a93d3dcf3369d869497067ef27"
PANELS = ("validation", "a", "b")
WORK = ("online", "lookup", "loose", "boards")
FLAGS = [
    "--edition=2024",
    "-Dwarnings",
    "-Copt-level=3",
    "-Ccodegen-units=1",
    "-Coverflow-checks=yes",
    "-Cstrip=symbols",
]


def check(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources():
    for name in ("sources.sha256", "library.sha256"):
        for line in (HERE / name).read_text().splitlines():
            digest, relative = line.split("  ", 1)
            check(sha(ROOT / relative) == digest, f"source changed: {relative}")


def keyset(folder=None):
    if folder is None:
        lines = (HERE / "reveal.txt").read_text().splitlines()
        keys = dict(zip(PANELS, map(bytes.fromhex, lines), strict=True))
    else:
        keys = {name: (folder / name).read_bytes() for name in PANELS}
    commitments = (HERE / "commitments.sha256").read_text().splitlines()
    check(len(set(keys.values())) == len(PANELS), "duplicate key")
    for line, name in zip(commitments, PANELS, strict=True):
        key = keys[name]
        check(len(key) == 32, "expected a 32-byte key")
        check(line == f"{hashlib.sha256(key).hexdigest()}  {name}", "wrong key")
    return keys


def purpose(key, name):
    data = hashlib.sha256(key + name.encode("ascii")).digest()
    return int.from_bytes(data[:8], "big")


def schedule(keys):
    maps = set()
    used = set()
    for name, key in keys.items():
        for block in range(1 if name == "validation" else 24):
            seed = 0x73000000 | (purpose(key, f"map-{block}") & 0xFFFFFF)
            check(seed not in maps, "map reused")
            maps.add(seed)
            order = sorted(WORK, key=lambda x: purpose(key, f"order-{block}-{x}"))
            for arm in order:
                tape = "online" if arm == "lookup" else arm
                streams = [purpose(key, f"{tape}-{block}-{j}") for j in (0, 1)]
                if arm != "lookup":
                    for stream in streams:
                        check(stream not in used, "tape reused")
                        used.add(stream)
                n, repeats = {
                    "online": (128, 4),
                    "lookup": (128, 4),
                    "loose": (32, 1),
                    "boards": (48 if name == "validation" else 96, 2),
                }[arm]
                yield name, block, arm, (seed, n, repeats, *streams)


def prepare(work, boards, weights, panels):
    """Use the original checks for each list of stored legal scores."""
    check(sha(weights) == WEIGHT, "wrong Stations model")
    sys.path.insert(0, str(HERE.parent / "conditioning"))
    from panels import panels as collect

    inputs = {"stations": weights}
    with collect() as (api, _):
        import positions

        keys = api.reveal()
        for panel in panels:
            inputs[panel] = work / panel
            groups = (
                ("validation",) if panel == "validation" else (panel + "0", panel + "1")
            )
            with inputs[panel].open("x", encoding="ascii") as f:
                for group in groups:
                    menus, _ = api.read(boards, group, keys[group])
                    check(len(menus) == 48, "wrong board count")
                    for menu in menus:
                        print(
                            len(menu.prior),
                            *menu.prior,
                            *menu.scores,
                            *(positions.factor(q, 1) for q in menu.scores),
                            file=f,
                        )
    return inputs


def build(work):
    """Build only the dependency-free core and this worker."""
    flags = FLAGS.copy()
    machine = platform.machine()
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.is_file() else []
    cpu = next(
        (x.split(":", 1)[-1].strip() for x in lines if x.startswith("model name")),
        machine,
    )
    features = next((x.split() for x in lines if x.startswith("flags")), [])
    if machine == "x86_64" and {"avx2", "fma"} <= set(features):
        flags.append("-Ctarget-feature=+avx2,+fma")
    lib = work / "libarbolearn.rlib"
    worker = work / "worker"
    subprocess.run(
        [
            "rustc",
            *flags,
            "--crate-name=arbolearn",
            "--crate-type=rlib",
            "--cfg",
            'feature="learning"',
            "--cfg",
            'feature="rl"',
            "--cfg",
            'feature="search"',
            "src/lib.rs",
            "-o",
            lib,
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            "rustc",
            *flags,
            "--extern",
            f"arbolearn={lib}",
            (HERE / "measure/worker.rs").relative_to(ROOT),
            "-o",
            worker,
        ],
        cwd=ROOT,
        check=True,
    )
    return worker, {
        "flags": flags,
        "worker": sha(worker),
        "library": sha(lib),
        "arch": machine,
        "cpu": cpu,
        "python": platform.python_version(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "pinned_cpus": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "sources": sha(HERE / "sources.sha256"),
    }


def run(worker, path, arm, args):
    lines = subprocess.check_output(
        [worker, path, arm, *map(str, args)], text=True, cwd=ROOT
    ).splitlines()
    header, count, slots, floor, prepare_ns, tv, gap = lines[0].split()
    check(header == "ROOTS" and int(count) == args[1], "wrong input size")
    return {
        "slots": int(slots),
        "minimum": float(floor),
        "prepare": int(prepare_ns),
        "tv": float(tv),
        "gap": float(gap),
        "rows": [line.split("\t") for line in lines[1:]],
    }
