"""Compile one worker with the verified terms kernel, optionally with CUDA."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
LEVELS = BASE.parent / "levels"
PINNED = {
    "packed.rs": "4ac390e8a2c3e500693a0113a9317cc1bc61a6e9b6a87bc4aef5a338c1ba170d",
    "image.rs": "907f2d380532228bad6f43f5abd47529dfc9ae17f8c07b27ccbb77943574917c",
    "view.rs": "6f9dd1c5f73b6e58f5250f6865b7c150069e27ef9ccf2b179a59fb62c50e1696",
    "kernel.rs": "c4f27f2190f3f47f9cdfba2ac598e7e585a5c0dda3253b3c33fcf840597704ae",
}
FILES = ("worker", "gpu", "model", "evidence", "direct", "audit")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def stage(work):
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("new work directory required")
    src = work / "src"
    src.mkdir()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        private = runpy.run_path(str(LEVELS / "terms" / "build.py"))["stage"](Path(tmp))
        for name, expected in PINNED.items():
            path = (
                Path(tmp) / "factor" / name if name == "packed.rs" else private / name
            )
            raw = path.read_bytes()
            if sha(raw) != expected:
                raise ValueError(f"changed reference input {name}")
            if name == "packed.rs":
                raw += b'\ninclude!("view.rs");\n'
            (src / name).write_bytes(raw)
    for name in FILES:
        (src / f"{name}.rs").write_bytes((BASE / f"{name}.rs").read_bytes())
    return src


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--deps", type=Path)
    args = p.parse_args()
    work = args.work.resolve()
    src = stage(work)
    exe = work / "worker"
    flags = [
        "--edition=2024",
        "-O",
        "-Dwarnings",
        "-Ccodegen-units=1",
        "-Cstrip=symbols",
    ]
    if args.deps:
        flags.extend(["--cfg=batch_gpu", f"@{args.deps.resolve()}"])
    cmd = [
        "rustc",
        *flags,
        f"--remap-path-prefix={work}=batches",
        src / "worker.rs",
        "-o",
        exe,
    ]
    subprocess.run(cmd, check=True, env=dict(os.environ, TMPDIR=str(work)))
    info = {
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True).splitlines(),
        "inputs": {f.name: sha(f.read_bytes()) for f in sorted(src.glob("*.rs"))},
        "response": sha(args.deps.read_bytes()) if args.deps else None,
        "worker": sha(exe.read_bytes()),
    }
    (work / "build.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
