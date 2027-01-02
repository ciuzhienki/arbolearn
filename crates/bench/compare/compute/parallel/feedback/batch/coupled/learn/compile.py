"""Stage the prototype modules and compile a Rust command with audited inputs."""
# usage: python3 -BS compile.py NAME DEST [--arm LINKER]

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from stage import ROOT, build

ROUND = [HERE / "round.rs", HERE / "round" / "integer.rs"]
TRAIN = [
    *ROUND,
    HERE.parent / "edge.rs",
    HERE / "trainer.rs",
    *(
        HERE / "trainer" / f"{part}.rs"
        for part in ("model", "score", "signal", "training")
    ),
]
EXTRA = {"packet": ROUND, "fit": TRAIN}


def compile_worker(name, out, arm=None):
    modules = ("coupled", "gradient") + (() if name == "packet" else ("owners",))
    build(out, arm, modules, HERE / f"{name}.rs", name)
    receipt = (out / "inputs.sha256").read_text()
    for path in EXTRA[name]:
        receipt += f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n"
    (out / "sources.sha256").write_text(receipt)
    print(name, hashlib.sha256(receipt.encode()).hexdigest(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=EXTRA)
    cli.add_argument("out", type=Path)
    cli.add_argument("--arm", type=Path)
    opt = cli.parse_args()
    compile_worker(opt.name, opt.out, opt.arm)
