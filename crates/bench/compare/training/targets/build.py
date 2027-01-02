"""Export frozen workers. Optionally count graph nodes in separate diagnostic builds."""
# usage: python3 -BS build.py DESTINATION ARM [--source TREE] [--inspect CRATE]

import argparse
import hashlib
import shutil
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "turing"))
import stage

BURN = Path("crates/burn")
CUDA = "cubecl-cuda-0.11.4"
CHECKSUM = "1d55b98f35f8e9fe6ec8a9b870100fb841a995b866ea3ca1a750d05c96fafc06"


def inventory(directory, paths):
    return "".join(
        f"{stage.sha(directory / name)}  {name}\n" for name in paths
    ).encode()


def diagnostic(crate, work):
    stage.check(stage.sha(crate) == CHECKSUM, "unexpected CUDA dependency")
    with tarfile.open(crate, "r:gz") as tar:
        tar.extractall(work, filter="data")
    source = work / CUDA / "src/compute/capture.rs"
    code = source.read_text()
    marker = "    nodes\n        .iter()\n        .take(num_read)"
    stage.check(code.count(marker) == 1, "unknown node count")
    code = code.replace(marker, '    eprintln!("graph_nodes {num_read}");\n' + marker)
    # Read the node types already queried by the memory allocation check.
    marker = "            matches!(\n                ty,"
    stage.check(code.count(marker) == 1, "unknown node type")
    code = code.replace(
        marker, '            eprintln!("graph_type {ty:?}");\n' + marker
    )
    source.write_text(code)
    manifest = work / BURN / "Cargo.toml"
    with manifest.open("a") as output:
        output.write(
            f'\n[patch.crates-io]\ncubecl-cuda = {{ path = "../../{CUDA}" }}\n'
        )
    lock = work / BURN / "Cargo.lock"
    pin = (
        'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
        f'checksum = "{CHECKSUM}"\n'
    )
    data = lock.read_text()
    stage.check(data.count(pin) == 1, "unknown version")
    lock.write_text(data.replace(pin, ""))
    return Path(CUDA) / "src/compute/capture.rs"


def prepare(destination, arm, *, source=None, inspect=None):
    stage.check(not destination.exists(), "use a new directory for this build")
    if source is None:
        stage.export(destination, "confirmation")
        source = destination
    receipt = source / "sources.sha256"
    stage.check(
        stage.sha(receipt) == stage.SOURCE["confirmation"], "baseline inventory"
    )
    original = receipt.read_bytes()
    paths = [Path(line.split("  ")[1]) for line in original.decode().splitlines()]
    if destination != source:
        destination.mkdir()
        for path in paths:
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / path, target)
    stage.check(inventory(destination, paths) == original, "changed baseline")
    if arm != "base":
        stage.patch(destination, HERE / (arm + ".patch"), reverse=False)
    if inspect:
        paths.append(diagnostic(inspect, destination))
    entries = inventory(destination, paths)
    (destination / "build.sha256").write_bytes(entries)
    print(arm, len(paths), hashlib.sha256(entries).hexdigest(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("arm", choices=["base", "narrow", "slots"])
    cli.add_argument("--source", type=Path, help="previously restored baseline")
    cli.add_argument("--inspect", type=Path, help="locked cubecl-cuda .crate file")
    args = cli.parse_args()
    prepare(args.destination, args.arm, source=args.source, inspect=args.inspect)
