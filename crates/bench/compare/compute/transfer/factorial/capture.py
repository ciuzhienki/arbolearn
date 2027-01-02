# usage: python3 -BS capture.py --records NEW_DIR
"""Exchange two exploration indices in a temporary copy of the frozen worker."""

import argparse
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "layout"))
import collect_layout as original
from replay import require


def panels():
    original.repeat.previous.verify("factorial/protocol.sha256", HERE)
    return original.panels()


def worker_text():
    source = (original.HERE / "worker.rs").read_text()
    old = "[(RULES[5], 4), (RULES[1], 3)]"
    require(source.count(old) == 1, "frozen menu")
    return source.replace(old, "[(RULES[5], 3), (RULES[1], 4)]")


def build(tmp):
    root = original.repeat.previous.ROOT
    original.repeat.previous.verify("core.sha256", root)
    game = original.shared(tmp)
    worker = tmp / "worker.rs"
    worker.write_text(worker_text())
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
    env = dict(os.environ, LAYOUT_GAME=str(game))
    cmd = [*flags, "--extern", f"arbolearn={tmp / 'libarbolearn.rlib'}", worker]
    subprocess.run([*cmd, "--test", "-o", tmp / "test"], env=env, check=True)
    subprocess.run([tmp / "test", "--test-threads=1"], check=True)
    subprocess.run([*cmd, "-o", tmp / "worker"], env=env, check=True)
    return tmp / "worker"


def main():
    parser = argparse.ArgumentParser(usage="python3 -BS capture.py --records NEW_DIR")
    parser.add_argument("--records", required=True, type=Path)
    records = parser.parse_args().records.resolve()
    runs = panels()
    records.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=records.parent) as tmp:
        worker = build(Path(tmp))
        for label, start, _ in runs:
            with (
                lzma.open(records / f"{label}.tsv.xz", "xb", preset=3) as out,
                subprocess.Popen([worker, str(start)], stdout=subprocess.PIPE) as proc,
            ):
                with proc.stdout as stream:
                    shutil.copyfileobj(stream, out)
                require(proc.wait() == 0, f"failed on {label}")


if __name__ == "__main__":
    main()
