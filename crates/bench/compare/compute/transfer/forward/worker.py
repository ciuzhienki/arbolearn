"""Build the successor check in a private copy of the previous benchmark."""

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
SWEEP = HERE.parent / "sweep"
sys.path.append(str(SWEEP))

import repeat


def verify():
    for line in (HERE / "source.sha256").read_text().splitlines():
        digest, path = line.split("  ")
        if path.startswith("/") or ".." in path.split("/"):
            raise ValueError("invalid path")
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"source mismatch {path}")


def substitute(path, old, new):
    data = path.read_text()
    if data.count(old) != 1:
        raise ValueError("unexpected benchmark layout")
    path.write_text(data.replace(old, new))


def build(work):
    verify()
    repeat.materialize(work)
    previous = (SWEEP / "sparse.rs").read_text()
    # Retain the exact same adapters for invoking and checking both solvers.
    start = previous.index("impl Mdp {")
    adapters = previous[start : previous.index("impl<R: DecisionRule", start)]
    substitute(
        work / "src/rl/mdp/_lookahead.rs",
        previous,
        adapters + (HERE / "forward.rs").read_text(),
    )
    screen = work / "src/screen.rs"
    substitute(screen, "w.parents", "w.probes")
    substitute(screen, "w.packed", "w.checked")
    repeat.compile_worker(work, "native")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    build(parser.parse_args().work.resolve())
