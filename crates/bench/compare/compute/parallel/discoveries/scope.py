"""Check source receipts, reproduce the prior library, and schedule paired blocks."""

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "endpoints"))
import experiment as base

ROOT, PANELS, check, sha = base.ROOT, base.PANELS, base.check, base.sha
CPUS = ("x86_64", "aarch64")
TASKS = ("stations", "boards")
BLOCKS = 24
PATCH = Path("crates/bench/measurements/discoveries.patch")
FLAGS = [
    "--edition=2024",
    "-Dwarnings",
    "-Copt-level=3",
    "-Ccodegen-units=1",
    "-Cstrip=symbols",
    "-Coverflow-checks=yes",
]


def inventory(manifest, root=ROOT):
    files = []
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        check(not path.is_absolute() and ".." not in path.parts, "invalid path")
        check(sha(root / path) == digest, f"wrong source for {name}")
        files.append(path)
    check(len(set(files)) == len(files) > 0, "empty or repeated source")
    return files


def sources():
    inventory(HERE / "sources.sha256")
    inventory(HERE / "library.sha256")
    return sha(HERE / "sources.sha256")


def open_keys(names=PANELS, folder=None):
    commitments = (HERE / "commitments.sha256").read_text().splitlines()
    keys = {}
    for i, (panel, row) in enumerate(zip(PANELS, commitments, strict=True)):
        if panel not in names:
            continue
        if folder:
            key = (folder / panel).read_bytes()
        else:
            key = bytes.fromhex((HERE / "reveal.txt").read_text().splitlines()[i])
        digest = hashlib.sha256(key).hexdigest()
        check(len(key) == 32 and row == f"{digest}  {panel}", "wrong panel key")
        keys[panel] = key
    check(len(set(keys.values())) == len(names), "missing or repeated panel")
    return keys


def schedule(keys):
    maps = set()
    seeds = set()
    indices, jobs = [], []
    for name, key in keys.items():
        for i in range(1 if name == "validation" else BLOCKS):
            seed = 0x76000000 | (base.purpose(key, f"map-{i}") & 0xFFFFFF)
            check(seed not in maps, "map collision")
            maps.add(seed)
            indices.append([name, i, base.purpose(key, f"index-{i}")])
            order = sorted(TASKS, key=lambda t: base.purpose(key, f"order-{i}-{t}"))
            for task in order:
                tapes = [base.purpose(key, f"{task}-{i}-{j}") for j in (0, 1)]
                jobs.append([name, i, task, [seed, *tapes]])
                seeds.update(tapes)
    seeds.update(row[-1] for row in indices)
    check(len(seeds) == 5 * len(indices), "stream collision")
    return indices, jobs


def prior(work):
    """Reverse only the measured change in a fresh scratch tree."""
    old = work / "previous"
    old.mkdir()
    extra = Path("examples/posterior/sampler/gradient.rs")
    for path in [*inventory(HERE / "library.sha256"), extra]:
        (old / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, old / path)
    subprocess.run(
        ["git", "apply", "--reverse", "-"],
        cwd=old,
        env={
            "PATH": os.environ.get("PATH", os.defpath),
            "GIT_CEILING_DIRECTORIES": str(old.parent.resolve()),
        },
        input=(ROOT / PATCH).read_bytes(),
        check=True,
    )
    files = inventory(base.HERE / "library.sha256", old)
    check(
        set(files) == {p.relative_to(old) for p in (old / "src").rglob("*.rs")},
        "unexpected modules in the previous library",
    )
    return old / "src/lib.rs"


def flags(cpu):
    check(cpu in CPUS, "expected a Linux x86-64 or AArch64 host")
    features = ["-Ctarget-feature=+avx2,+fma"] if cpu == CPUS[0] else []
    return [*FLAGS, f"--target={cpu}-unknown-linux-gnu", *features]


def build(work):
    """Build for the native host. Only the x86-64 collector measures the teacher."""
    cpu = platform.machine()
    sources()
    old = prior(work)
    compiler = [
        "rustc",
        *flags(cpu),
        "--remap-path-prefix",
        f"{Path.home()}=local",
    ]
    cfg = ["--crate-name", "arbolearn", "--crate-type", "rlib"]
    for feature in ("learning", "rl", "search"):
        cfg.extend(["--cfg", f'feature="{feature}"'])

    def run(*args):
        subprocess.run([*compiler, *args], cwd=ROOT, check=True)

    link = ["--extern", f"arbolearn={work}/libarbolearn.rlib"]
    run(*cfg, "src/lib.rs", "-o", work / "libarbolearn.rlib")
    run(*cfg, "-Cmetadata=prior", old, "-o", work / "liboriginal.rlib")
    run(
        *link,
        "--extern",
        f"original={work}/liboriginal.rlib",
        (HERE / "index/pair.rs").relative_to(ROOT),
        "-o",
        work / "tester",
    )
    if cpu == CPUS[0]:
        run(
            *link, (HERE / "measure/worker.rs").relative_to(ROOT), "-o", work / "worker"
        )
    return work


def binaries(folder, cpu):
    names = ["libarbolearn.rlib", "liboriginal.rlib", "tester"]
    if cpu == CPUS[0]:
        names.append("worker")
    return {name: sha(folder / name) for name in names}


def header(folder, cpu, pinned):
    return {
        "arch": cpu,
        "pinned": pinned,
        "flags": flags(cpu),
        "sources": sources(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "python": platform.python_version(),
        "binaries": binaries(folder, cpu),
    }
