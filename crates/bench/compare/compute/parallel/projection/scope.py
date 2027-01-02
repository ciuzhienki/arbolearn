"""Input schedules, source checks and dependency-free builds."""

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "centering"
sys.path.insert(1, str(LEGACY))
import frozen as prior

base = prior.previous
ROOT = prior.ROOT
PANELS = prior.PANELS
TASKS = prior.TASKS
check = prior.check
sha = prior.sha
BLOCKS = 24
L, H = prior.L, prior.H
CENTERS = {
    "Low": L,
    "Unit": 1 << 24,
    "Middle": L + (H - L) // 2,
    "Quarter": L + (H - L) // 4,
    "High": H,
}
VIEWS = (2, 4, 8)
GAINS = (
    "Raw",
    "Move",
    "Ordered",
    "Pair",
    "Cross",
    "ValueFirst",
    *(f"{c}{n}" for n in (8, 2) for c in CENTERS),
    "Flow8",
    "Stages8",
    "Stages2",
    "Stages4",
    *(f"{c}4" for c in CENTERS),
)
POLICIES = (
    "Prior",
    "Dense",
    "Fill",
    "Step",
    "Signed",
    "Budget",
    "Increment",
    "Reverse",
    "Forward",
    "Certified",
)
HISTORY = ("Signed1", "Budget1", "Signed4", "Budget4")
CLOCKS = (
    "Joint2",
    "Joint8",
    "Joint4",
    "Stages4",
    "Double",
    "Stages2",
    "Stages8",
    "Reverse",
    "Forward",
    "Certified",
)
LIVE = (
    "Teacher",
    "Record",
    "Coupled",
    "Full",
    "Cache",
    "LiveJoint2",
    "LiveJoint8",
    "LiveJoint4",
    "LiveStages",
)


def sources():
    for inventory in (HERE / "sources.sha256", base.HERE / "library.sha256"):
        for line in inventory.read_text().splitlines():
            digest, name = line.split("  ", 1)
            check(sha(ROOT / name) == digest, f"wrong inputs for {name}")
    return sha(HERE / "sources.sha256")


def open_keys(names, folder=None):
    lines = (HERE / "commitments.sha256").read_text().splitlines()
    keys = {}
    for panel, line in zip(PANELS, lines, strict=True):
        if panel not in names:
            continue
        if folder:
            key = (folder / panel).read_bytes()
        else:
            key = bytes.fromhex(
                (HERE / "reveal.txt").read_text().splitlines()[PANELS.index(panel)]
            )
        check(
            len(key) == 32 and line == f"{hashlib.sha256(key).hexdigest()}  {panel}",
            "key mismatch",
        )
        keys[panel] = key
    check(len(set(keys.values())) == len(names), "missing or repeated panel key")
    return keys


def schedule(keys):
    jobs = []
    maps = set()
    tapes = set()
    for panel, key in keys.items():
        for block in range(1 if panel == "validation" else BLOCKS):
            seed = 0x75000000 | (base.purpose(key, f"map-{block}") & 0xFFFFFF)
            check(seed not in maps, "map collision")
            maps.add(seed)
            for task in sorted(
                TASKS, key=lambda t: base.purpose(key, f"order-{block}-{t}")
            ):
                digits = [
                    base.purpose(key, f"{task}-{block}-{word}")
                    for word in ("draw", "gaps", "timing")
                ]
                for tape in digits:
                    check(tape not in tapes, "seed collision")
                    tapes.add(tape)
                jobs.append([panel, block, task, [seed, *digits]])
    return jobs


def earlier():
    return [j for j in prior.schedule(prior.reveal(), PANELS[1:]) if j[2] == "boards"]


def portable(data):
    header, *lines = (HERE / "portable.tsv").read_text().splitlines()
    check(
        header == "target\tbinary_sha256\trows\tbytes\toutput_sha256",
        "wrong CPU columns",
    )
    for line, cpu in zip(lines, ("x86_64", "aarch64"), strict=True):
        target, binary, rows, n, digest = line.split("\t")
        check(
            target == cpu + "-unknown-linux-gnu" and len(bytes.fromhex(binary)) == 32,
            "CPU target",
        )
        check(
            int(rows) == len(data.splitlines()) == 192 and int(n) == len(data),
            "CPU size",
        )
        check(hashlib.sha256(data).hexdigest() == digest, "wrong CPU readouts")


def build(work, *, tests=False):
    info = Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.is_file() else []
    cpu = platform.machine()
    name = next(
        (x.split(":", 1)[-1].strip() for x in lines if x.startswith("model name")), cpu
    )
    features = next((x.split() for x in lines if x.startswith("flags")), [])
    flags = base.FLAGS.copy()
    if cpu == "x86_64" and {"avx2", "fma"} <= set(features):
        flags.append("-Ctarget-feature=+avx2,+fma")
    compiler = ["rustc", *flags]
    cfg = [x for f in ("learning", "rl", "search") for x in ("--cfg", f'feature="{f}"')]
    lib = work / "libarbolearn.rlib"
    subprocess.run(
        [
            *compiler,
            "--crate-name=arbolearn",
            "--crate-type=rlib",
            *cfg,
            "src/lib.rs",
            "-o",
            lib,
        ],
        cwd=ROOT,
        check=True,
    )
    link = ["--extern", f"arbolearn={lib}"]
    old = (HERE.parent / "gradients/worker.rs").read_text()
    part = work / "coefficients.rs"
    part.write_text(old[old.index("fn coefficients(") : old.index("struct Pilot {")])
    worker = work / "worker"
    subprocess.run(
        [*compiler, *link, (HERE / "measure/main.rs").relative_to(ROOT), "-o", worker],
        cwd=ROOT,
        check=True,
        env={**os.environ, "ARBOLEARN_COEFFICIENTS": str(part)},
    )
    if tests:
        binary = work / "posterior"
        subprocess.run(
            [
                *compiler,
                *cfg,
                *link,
                "--test",
                "examples/posterior/main.rs",
                "-o",
                binary,
            ],
            cwd=ROOT,
            check=True,
        )
        subprocess.run([binary, "--test-threads=1"], cwd=ROOT, check=True)
        subprocess.run(
            [sys.executable, "-BS", HERE / "stages/crosscheck.py", binary],
            cwd=ROOT,
            check=True,
        )
        target = work / "portable"
        subprocess.run(
            [*compiler, *link, (HERE / "portable.rs").relative_to(ROOT), "-o", target],
            cwd=ROOT,
            check=True,
        )
        portable(subprocess.check_output([target]))
    return worker, {
        "flags": flags,
        "worker": sha(worker),
        "library": sha(lib),
        "arch": cpu,
        "cpu": name,
        "pinned": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "python": platform.python_version(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "sources": sha(HERE / "sources.sha256"),
    }


if __name__ == "__main__":
    portable(subprocess.check_output([Path(sys.argv[1]).resolve()]))
    print("Matched 192 synthetic packets on the two CPU architectures")
