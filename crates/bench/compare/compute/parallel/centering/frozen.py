"""Inputs, commitments, CPU builds and checks for the sparse training study."""

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEIGHBOR = HERE.parent / "endpoints"
sys.path.insert(1, str(HERE.parent))
from endpoints import experiment as previous

ROOT = previous.ROOT
BOARDS = previous.GO
WEIGHTS = previous.NEURAL
PANELS = previous.PANELS
MODEL = previous.WEIGHT
check = previous.check
sha = previous.sha
TASKS = ("stations", "boards")
RATES = (0.0, 0.0625, 0.25, 1.0, 2.0, 4.0, 8.0, 16.0)
NAMES = ("Winner", "Fill", "Signed", "Budget", "Dense", "Prior")
READOUT = ("Legacy", "Two", "Joint", "Scalar", "Biased")
LIVE = ("Teacher", "Record", "Full", "Cache", "Original")
L, H = 6_171_993, 45_605_201
REPEATS = 16
BLOCKS = 24


def sources():
    for manifest in (HERE / "sources.sha256", NEIGHBOR / "library.sha256"):
        for line in manifest.read_text().splitlines():
            digest, name = line.split("  ", 1)
            check(sha(ROOT / name) == digest, f"source mismatch for {name}")
    return sha(HERE / "sources.sha256")


def reveal(folder=None):
    if folder is None:
        values = list(
            map(bytes.fromhex, (HERE / "reveal.txt").read_text().splitlines())
        )
        keys = dict(zip(PANELS, values, strict=True))
    else:
        keys = {name: (folder / name).read_bytes() for name in PANELS}
    lines = (HERE / "commitments.sha256").read_text().splitlines()
    check(len(set(keys.values())) == len(PANELS), "duplicate panel key")
    for name, line in zip(PANELS, lines, strict=True):
        key = keys[name]
        check(
            len(key) == 32 and line == f"{hashlib.sha256(key).hexdigest()}  {name}",
            "wrong key",
        )
    return keys


def schedule(keys, panels=PANELS):
    jobs = []
    used = set()
    maps = set()
    for panel, key in keys.items():
        for block in range(1 if panel == "validation" else BLOCKS):
            seed = 0x74000000 | (previous.purpose(key, f"map-{block}") & 0xFFFFFF)
            check(seed not in maps, "map reused")
            maps.add(seed)
            for task in sorted(
                TASKS, key=lambda t: previous.purpose(key, f"order-{block}-{t}")
            ):
                seeds = [
                    previous.purpose(key, f"{task}-{block}-{t}")
                    for t in ("draw", "gaps", "timing")
                ]
                for s in seeds:
                    check(s not in used, "tape reused")
                    used.add(s)
                if panel in panels:
                    jobs.append([panel, block, task, [seed, *seeds]])
    return jobs


def compile_cpu(work, *, tests=False):
    machine = platform.machine()
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.is_file() else []
    cpu = next(
        (s.split(":", 1)[-1].strip() for s in lines if s.startswith("model name")),
        machine,
    )
    features = next((s.split() for s in lines if s.startswith("flags")), [])
    flags = previous.FLAGS.copy()
    if machine == "x86_64" and {"avx2", "fma"} <= set(features):
        flags.append("-Ctarget-feature=+avx2,+fma")
    build = ["rustc", *flags]
    configs = [
        s for f in ("learning", "rl", "search") for s in ("--cfg", f'feature="{f}"')
    ]
    lib = work / "libarbolearn.rlib"
    worker = work / "worker"
    subprocess.run(
        [
            *build,
            "--crate-name=arbolearn",
            "--crate-type=rlib",
            *configs,
            "src/lib.rs",
            "-o",
            lib,
        ],
        check=True,
        cwd=ROOT,
    )
    external = ["--extern", f"arbolearn={lib}"]
    # The prior study keeps the triangular coefficients in its standalone executable.
    # Compile that exact function into our control without importing its main program.
    source = (HERE.parent / "gradients/worker.rs").read_text()
    part = source[source.index("fn coefficients(") : source.index("struct Pilot {")]
    coefficients = work / "coefficients.rs"
    coefficients.write_text(part)
    subprocess.run(
        [*build, *external, (HERE / "measure/main.rs").relative_to(ROOT), "-o", worker],
        check=True,
        cwd=ROOT,
        env={**os.environ, "ARBOLEARN_COEFFICIENTS": str(coefficients)},
    )
    if tests:
        binary = work / "posterior"
        subprocess.run(
            [
                *build,
                *configs,
                *external,
                "--test",
                "examples/posterior/main.rs",
                "-o",
                binary,
            ],
            cwd=ROOT,
            check=True,
        )
        for oracle in (NEIGHBOR / "crosscheck.py", HERE / "oracle/crosscheck.py"):
            subprocess.run(
                [sys.executable, "-BS", oracle, binary], cwd=ROOT, check=True
            )
        subprocess.run(
            [sys.executable, "-BS", HERE / "oracle/check.py"], cwd=ROOT, check=True
        )
        portable = work / "portable"
        subprocess.run(
            [
                *build,
                *external,
                (HERE / "portable.rs").relative_to(ROOT),
                "-o",
                portable,
            ],
            cwd=ROOT,
            check=True,
        )
        portable_check(subprocess.check_output([portable]))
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


def portable_check(data):
    rows = (HERE / "portable.tsv").read_text().splitlines()
    check(
        rows[0] == "target\tbinary_sha256\trows\tbytes\toutput_sha256",
        "wrong CPU header",
    )
    targets = ("x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu")
    for target, line in zip(targets, rows[1:], strict=True):
        name, binary, count, size, digest = line.split("\t")
        check(name == target and len(bytes.fromhex(binary)) == 32, "bad CPU target")
        check(
            len(data.splitlines()) == int(count) == 256 and len(data) == int(size),
            "wrong packet count or size",
        )
        check(hashlib.sha256(data).hexdigest() == digest, "CPU mismatch")
    print("Matched 256 signed packets and conditional probabilities on both CPUs")


if __name__ == "__main__":
    portable_check(subprocess.check_output([Path(sys.argv[1]).resolve()]))
