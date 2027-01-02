"""Stage the live replay probe against the published, locked Burn crates."""

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / "live"
sys.path[:0] = [str(LIVE), str(HERE.parent)]
from live import stage as baseline

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
CHECKSUM = "3ae93fbc40f7cd0aab5deb1c94906a1bd40729ea6df9f3bcce586b1047a13b9c"


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(data)


def module(work, parent, src, name, visibility="pub(crate)"):
    folder = work / "burn/src" / parent
    data = src if isinstance(src, bytes) else (HERE / f"{src}.rs").read_bytes()
    put(folder / f"{name}.rs", data)
    with folder.with_suffix(".rs").open("a") as out:
        out.write(f"\n{visibility} mod {name};\n")


def cuda(work, layout):
    baseline.apply_live(work)
    for name in (
        "graph/groups/banks/state.rs",
        "graph/groups/live.rs",
        "q_control/rolling/continuation.rs",
    ):
        path = work / "burn/bench" / name
        put(path, (LIVE / path.name).read_bytes())
    put(
        work / baseline.TEST,
        b"\n".join(
            (LIVE / name).read_bytes() for name in ("timing.rs", "trace.rs", "solo.rs")
        ),
    )
    baseline.install_controls(work)
    baseline.install(work, layout, baseline.apply)
    baseline.apply(work, str(HERE / "session"))


def stage(work, cpu, layout):
    work.mkdir()
    probes = baseline.copy_source(work, cuda=not cpu)
    lock = work / "burn/Cargo.lock"
    original = lock.read_bytes()
    packages = tomllib.loads(original.decode())["package"]
    (optim,) = (p for p in packages if p["name"] == "burn-optim")
    if (optim["version"], optim["source"], optim["checksum"]) != (
        "0.22.1",
        REGISTRY,
        CHECKSUM,
    ):
        raise ValueError("expected published burn-optim 0.22.1")
    if cpu:
        module(work, "dqn", "check", "probe_check", "pub")
        module(work, "planning", "policy", "probe_policy")
        put(work / "burn/src/_adam/bridge/faults.rs", (HERE / "faults.rs").read_bytes())
        put(
            work / "burn/src/bin/probe.rs",
            b"fn main() -> Result<(), Box<dyn std::error::Error>> {\n"
            b"    mcts_burn::dqn::probe_check::run()\n}\n",
        )
    else:
        cuda(work, layout)
    module(work, "_adam", probes.get("bridge.rs", "bridge"), "bridge")
    module(work, "dqn", "session", "session")
    features = "cpu" if cpu else baseline.CARGO[baseline.CARGO.index("--features") + 1]
    put(work / "features.txt", (features + "\n").encode())
    put(work / "build.py", (HERE / "build.py").read_bytes())
    if lock.read_bytes() != original:
        raise ValueError("the staged Cargo.lock changed")
    return probes


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="new disposable directory")
    cli.add_argument("--cpu", action="store_true", help="run the Flex transfer checks")
    cli.add_argument("--layout", choices=baseline.VARIANTS, default="separate")
    cli.add_argument("--build", action="store_true", help="compile and run the tests")
    args = cli.parse_args()
    if args.cpu and args.layout != "separate":
        cli.error("projection variants require the CUDA worker")
    work = args.directory.resolve()
    stage(work, args.cpu, args.layout)
    if args.build:
        subprocess.run([sys.executable, "-BS", work / "build.py"], check=True)
