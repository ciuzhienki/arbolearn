# usage: python3 -BS gather.py --records NEW_DIR
"""Reuse the layout worker with three policies and two AE assignments."""

import argparse
import hashlib
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "layout"))
import collect_layout as previous
from replay import require


def ranges(lines, protocol, old):
    runs = []
    for name, line in zip("ab", lines, strict=True):
        label, raw = line.split("\t")
        draw = bytes.fromhex(raw)
        digest = hashlib.sha256(draw).hexdigest()
        require(
            label == name
            and len(draw) == 32
            and f"{name.upper()} uses `{digest}`" in protocol,
            "seed commitment",
        )
        first = int.from_bytes(draw[:6], "big") * 65536
        require(
            all(first + 384 <= s or s + n <= first for _, s, n in old + runs), "overlap"
        )
        runs.append((name, first, 384))
    return runs


def panels():
    previous.repeat.previous.verify("initial/protocol.sha256", HERE)
    old = [
        *previous.repeat.previous.panels(),
        *previous.repeat.panels(),
        *previous.matched.panels(),
        *previous.panels(),
    ]
    return ranges(
        (HERE / "seeds.tsv").read_text().splitlines(),
        (HERE / "protocol.md").read_text(),
        old,
    )


def worker_text():
    source = (previous.HERE / "worker.rs").read_text()
    for old, new in (
        (
            "fn main() -> io::Result<()> {",
            """fn main() -> io::Result<()> {
    if env::args().nth(1).as_deref() == Some("--smoke") {
        for seed in 901..903 {
            history(seed, &mut io::stdout())?;
        }
        return Ok(());
    }""",
        ),
        ('[("AE", [7, 11]), ("BE", [8, 11])]', '[("AE", [7, 11])]'),
        (
            "    for partition in 0..3 {\n            plan.zone",
            "    for partition in 0..2 {\n            plan.zone",
        ),
        (
            "[(RULES[5], 4), (RULES[1], 3)]",
            "[(RULES[5], 4), (RULES[2], 4), (RULES[1], 4)]",
        ),
        ("12 * 384 * 3", "6 * 384 * 3"),
    ):
        require(source.count(old) == 1, "unexpected layout worker")
        source = source.replace(old, new)
    return source


def build(tmp):
    root = previous.repeat.previous.ROOT
    previous.repeat.previous.verify("core.sha256", root)
    flags = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1"]
    subprocess.run(
        [
            *flags,
            "--crate-type",
            "rlib",
            "--crate-name",
            "arbolearn",
            "--cfg",
            'feature="learning"',
            "--cfg",
            'feature="rl"',
            "--out-dir",
            tmp,
            "src/lib.rs",
        ],
        check=True,
        cwd=root,
    )
    env = dict(os.environ, LAYOUT_GAME=str(previous.shared(tmp)))
    worker = tmp / "worker.rs"
    worker.write_text(worker_text())
    previous.repeat.previous.verify("initial/generated.sha256", tmp)
    cmd = [*flags, "--extern", f"arbolearn={tmp / 'libarbolearn.rlib'}", worker]
    subprocess.run([*cmd, "--test", "-o", tmp / "test"], env=env, check=True)
    subprocess.run([tmp / "test", "--test-threads=1"], check=True)
    subprocess.run([*cmd, "-o", tmp / "worker"], env=env, check=True)
    subprocess.run(
        [sys.executable, "-BS", HERE / "test_initial.py", "--worker", tmp / "worker"],
        check=True,
    )
    return tmp / "worker"


def main():
    parser = argparse.ArgumentParser(usage="python3 -BS gather.py --records NEW_DIR")
    parser.add_argument("--records", required=True, type=Path)
    records = parser.parse_args().records.resolve()
    runs = panels()
    records.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=records.parent) as tmp:
        worker = build(Path(tmp))
        for label, first, _ in runs:
            with (
                lzma.open(records / f"{label}.tsv.xz", "xb", preset=3) as out,
                subprocess.Popen([worker, str(first)], stdout=subprocess.PIPE) as proc,
            ):
                with proc.stdout as stream:
                    shutil.copyfileobj(stream, out)
                require(proc.wait() == 0, f"failed on {label}")


if __name__ == "__main__":
    main()
