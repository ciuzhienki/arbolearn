# usage: python3 -BS collect.py --records NEW_DIR [--stage tune|blind|all]
"""Assemble the instrumented simulator and collect paired trials."""

import argparse
import hashlib
import lzma
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scoring import DRIFT, HERE, ROOT, require

PRELIM = (("develop", 19410000, 32), ("validate", 19420000, 128))
RUST = ("study.rs", "pairs.rs", "evaluate.rs", "tests/worker.rs")


def inventory(name, folder):
    files = set()
    for line in (HERE / name).read_text().splitlines():
        h, k = line.split("  ", 1)
        f = folder / k
        require(
            k not in files
            and not f.is_symlink()
            and f.is_file()
            and hashlib.sha256(f.read_bytes()).hexdigest() == h,
            f"changed file {k}",
        )
        files.add(k)
    require(files, f"empty inventory {name}")
    return files


def sources():
    src = inventory("source.sha256", ROOT)
    own = (
        *RUST,
        "moments.rs",
        "collect.py",
        "review.py",
        "test_review.py",
        "scoring.py",
        "worlds.py",
        "analysis.py",
        "protocol.md",
    )
    needed = (
        [HERE / f for f in own]
        + [DRIFT / f for f in ("game.rs", "model.py", "seeds.tsv")]
        + [DRIFT.parent / "replay.py", ROOT / "src/lib.rs"]
    )
    require(
        all(str(f.relative_to(ROOT)) in src for f in needed),
        "source inventory incomplete",
    )


def ranges(text, protocol, prior):
    result = list(PRELIM)
    reserved = {int(v.split()[1][:12], 16) for v in prior.splitlines()}
    for label, line in zip("ab", text.splitlines(), strict=True):
        k, value = line.split("\t")
        raw = bytes.fromhex(value)
        h = hashlib.sha256(raw).hexdigest()
        require(
            k == label and len(raw) == 32 and f"{k.upper()} uses `{h}`" in protocol,
            "commitment",
        )
        prefix = int.from_bytes(raw[:6], "big")
        require(prefix >= 1024 and prefix not in reserved, "overlap")
        reserved.add(prefix)
        result.append((k, prefix << 16, 384))
    return tuple(result)


def panels():
    required = {"source.sha256", "preliminary.sha256", "grid.tsv", "selection.tsv"}
    require(inventory("selection.sha256", HERE) == required, "selection inventory")
    return ranges(
        (HERE / "seeds.tsv").read_text(),
        (HERE / "protocol.md").read_text(),
        (DRIFT / "seeds.tsv").read_text(),
    )


def assemble(folder):
    for f in RUST:
        path = folder / f
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((HERE / f).read_bytes())
    game = (DRIFT / "game.rs").read_bytes() + (HERE / "moments.rs").read_bytes()
    require(
        hashlib.sha256(game).hexdigest()
        == "cd8c5e2bc6f9b8c408ac375d411540eed15b48ce7ad4f78d1a5a6e30fb9f4c41",
        "generated simulator",
    )
    (folder / "moments.rs").write_bytes(game)


def build(tmp):
    assemble(tmp)
    flags = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1"]
    subprocess.run(
        [
            *flags,
            "--crate-name",
            "arbolearn",
            "--crate-type",
            "rlib",
            "--cfg",
            'feature="search"',
            "--out-dir",
            tmp,
            "src/lib.rs",
        ],
        cwd=ROOT,
        check=True,
    )
    cmd = [
        *flags,
        "--extern",
        f"arbolearn={tmp / 'libarbolearn.rlib'}",
        tmp / "study.rs",
    ]
    subprocess.run([*cmd, "--test", "-o", tmp / "test"], check=True)
    subprocess.run([tmp / "test", "--test-threads=1"], check=True)
    subprocess.run([*cmd, "-o", tmp / "study"], check=True)
    subprocess.run(
        [sys.executable, "-BS", HERE / "test_review.py", "--worker", tmp / "study"],
        check=True,
    )
    return tmp / "study"


def gather(worker, folder, runs):
    folder.mkdir(parents=True, exist_ok=False)
    for name, start, n in runs:
        command = [worker, str(start), str(n)]
        if name in ("a", "b"):
            command.append("blind")
        with (
            lzma.open(folder / f"{name}.tsv.xz", "xb", preset=3) as f,
            subprocess.Popen(command, stdout=subprocess.PIPE) as p,
        ):
            with p.stdout as stream:
                shutil.copyfileobj(stream, f)
            require(p.wait() == 0, "collection failed")


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS collect.py --records NEW_DIR [--stage tune|blind|all]"
    )
    parser.add_argument("--stage", choices=("tune", "blind", "all"), default="all")
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    sources()
    runs = PRELIM if args.stage == "tune" else panels()
    if args.stage == "blind":
        runs = runs[2:]
    target = args.records.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        gather(build(Path(tmp)), target, runs)


if __name__ == "__main__":
    main()
