# usage: python3 -BS build.py DIRECTORY [--discover]
"""Build one isolated CPU example. The original crate remains untouched."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM = HERE.parents[1] / "system"
sys.path.insert(1, str(SYSTEM))
import stage

CART = stage.BURN / "examples/braking.rs"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source():
    named = [HERE / "build.py", CART, *sorted(HERE.glob("*.rs"))]
    checks = [f"{digest(''.join(stage.inputs()).encode())}  system/stage.py:inputs\n"]
    checks.extend(
        f"{digest(f.read_bytes())}  {f.relative_to(stage.ROOT)}\n" for f in named
    )
    return "".join(checks)


def prepare(folder):
    old = source()
    stage.prepare(folder)
    cart = CART.read_text()
    fragment = cart[cart.index("type View = ") : cart.index("fn score(")]
    cpu = folder / "bench/q_control/plan/cpu"
    parts = cpu / "braking"
    parts.mkdir()
    (parts / "cart.inc").write_text(fragment)
    for path in HERE.glob("*.rs"):
        shutil.copyfile(
            path, parts / ("mod.rs" if path.name == "worker.rs" else path.name)
        )
    with cpu.with_suffix(".rs").open("a") as out:
        out.write("\nmod braking;\n")
    (folder / "bench/q_control.rs").write_text(
        "fn main() -> Result<(), Box<dyn std::error::Error>> {\n"
        "    arbolearn_burn::dqn::plan::MlpSchedule::braking_screen()\n"
        "}\n"
    )
    if source() != old:
        raise ValueError("sources changed while preparing the private example")
    (folder / "source.sha256").write_text(old)


def build(folder, discover):
    if not discover and source() != (HERE / "source.sha256").read_text():
        raise ValueError("unexpected source inputs")
    prepare(folder)
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("CARGO_PROFILE_")
        and name
        not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")
        and not (name.startswith("CARGO_TARGET_") and name.endswith("_RUSTFLAGS"))
    }
    env.update(CARGO_INCREMENTAL="0", CARGO_NET_OFFLINE="true", RAYON_NUM_THREADS="1")
    env.setdefault("CARGO_TARGET_DIR", str(folder / "target"))
    command = [
        "cargo",
        "build",
        "--manifest-path",
        folder / "Cargo.toml",
        "--release",
        "--locked",
        "--offline",
        "--features",
        "cpu-fast,mlp-plan",
        "--example",
        "q_control",
        "--message-format=json-render-diagnostics",
    ]
    stream = subprocess.check_output(command, env=env)
    outputs = [
        Path(row["executable"])
        for row in map(json.loads, stream.splitlines())
        if row["reason"] == "compiler-artifact"
        and row["target"]["name"] == "q_control"
        and row.get("executable")
    ]
    if len(outputs) != 1:
        raise ValueError("missing example binary")
    worker = folder / "worker"
    shutil.copyfile(outputs[0], worker)
    worker.chmod(0o700)
    if source() != (folder / "source.sha256").read_text() or digest(
        outputs[0].read_bytes()
    ) != digest(worker.read_bytes()):
        raise ValueError("source or binary changed during the build")
    subprocess.run([worker, "self-test"], check=True, env=env)
    versions = [stage.version(tool) for tool in ("cargo", "rustc")]
    (folder / "worker.tsv").write_text(
        "\t".join([digest(worker.read_bytes()), *versions]) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--discover", action="store_true")
    args = parser.parse_args()
    build(args.directory.resolve(), args.discover)
