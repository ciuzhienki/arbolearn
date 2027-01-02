"""Build the small trial in isolation and verify its evidence inventory."""

import hashlib
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
RISK = HERE.parent
RNG = ["rng.rs", "rng/_quantile.rs", "rng/_stratified.rs"]
RS = ["trial.rs", "policy.rs", "score.rs", "observation.rs", "tests/mod.rs"]
PY = [
    "build.py",
    "audit.py",
    "results.py",
    "statistics_check.py",
    "review.py",
    "tests/test_deadline.py",
]
OLDER = [
    ".",
    "reuse",
    "minimum",
    "suffix",
    "commitment",
    "execution",
    "budget",
    "refit",
    "paths",
    "wait",
    "flip",
]
PILOT = 13133587921081619496
SELECT = {"history": 128, "development": 128, "validation": 128}
BLIND = {"blind1": 1024, "blind2": 1024}
H = (22, 26, 30, 34, 42)
CAPS = (0, 200, 300)
NAMES = ("Route", "Free", "Match", "Refresh", "Finish")
WIDTH = 425


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def table(rows):
    return "".join(
        "\t".join(f"{x:.10g}" if isinstance(x, float) else str(x) for x in r) + "\n"
        for r in rows
    )


def write(file, data):
    with file.open("x", encoding="utf-8") as f:
        f.write(data)


def inventory():
    paths = [HERE / p for p in (*PY, *RS, "commitments.tsv", "protocol.md")]
    paths += [ROOT / "src" / p for p in RNG]
    paths += [RISK / d / "seeds.tsv" for d in OLDER]
    require(all(p.is_file() and not p.is_symlink() for p in paths), "source inventory")
    return "".join(
        f"{digest(p.read_bytes())}  {p.relative_to(ROOT).as_posix()}\n"
        for p in sorted(paths)
    )


def seeds(file, phases):
    expected = dict(
        line.split() for line in (HERE / "commitments.tsv").read_text().splitlines()
    )
    require(expected.keys() == (SELECT | BLIND).keys(), "phase commitments")
    busy = {
        int(line.split()[1]) >> 18
        for name in OLDER
        for line in (RISK / name / "seeds.tsv").read_text().splitlines()
    }
    busy.update(s >> 18 for s in (PILOT, PILOT ^ (1 << 48), 71, 42424242))
    out = {}
    for line in file.read_bytes().splitlines(keepends=True):
        label, num = line.decode().split()
        key = int(num)
        require(
            label not in out and expected.get(label) == digest(line), "seed commitment"
        )
        require(0 <= key < 2**64 and key >> 18 not in busy, "overlapping seed")
        busy.add(key >> 18)
        out[label] = key
    require(out.keys() == phases.keys(), "wrong seed list")
    return out


def archive(folder):
    allowed = {f"{phase}.bin" for phase in SELECT | BLIND} | {
        "preparation.tsv",
        "evaluation.tsv",
    }
    require(
        folder.is_dir() and {f.name for f in folder.iterdir()} == allowed,
        "archive is missing records or has extra files",
    )
    for p in folder.iterdir():
        require(
            not p.is_symlink() and p.is_file() and p.stat().st_size > 0,
            "unsafe or empty record",
        )
    return "".join(
        f"{digest((folder / name).read_bytes())}  {name}\n" for name in sorted(allowed)
    )


def compile_trial(tmp, mode="release"):
    (tmp / "rng").mkdir()
    (tmp / "tests").mkdir()
    for name in RNG:
        shutil.copyfile(ROOT / "src" / name, tmp / name)
    for name in RS:
        shutil.copyfile(HERE / name, tmp / name)
    tests = mode in ("test", "test-lint")
    lint = mode in ("lint", "test-lint")
    command = ["clippy-driver" if lint else "rustc", "--edition=2024", "-Dwarnings"]
    if tests:
        command += ["--test"]
    if lint:
        command += ["--emit=metadata"]
    elif not tests:
        command += ["-C", "opt-level=3", "-C", "codegen-units=1", "-C", "strip=symbols"]
    exe = tmp / "trial"
    subprocess.run([*command, "trial.rs", "-o", str(exe)], cwd=tmp, check=True)
    return exe
