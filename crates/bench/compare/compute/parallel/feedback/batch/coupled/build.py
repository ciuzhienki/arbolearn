"""Compile the joint sampler in a private copy with the measured Rust flags."""
# usage: python3 -BS build.py DEST [--arm LINKER]

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage import ROOT, build


def prepare(out, compiler, worker="check", *, extra=()):
    build(out, compiler, ("coupled", "gradient"), HERE / (worker + ".rs"), worker)
    sources = (out / "inputs.sha256").read_text()
    for path in [HERE / "edge.rs", Path(__file__).resolve(), *extra]:
        sources += f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n"
    (out / "sources.sha256").write_text(sources)
    print("joint", hashlib.sha256(sources.encode()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--arm", type=Path)
    args = cli.parse_args()
    prepare(args.dest, args.arm)
