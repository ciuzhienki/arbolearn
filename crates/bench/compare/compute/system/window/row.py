# usage: python3 -BS row.py BUILD OUTPUT
"""Build the arithmetic example with a local, trusted build's GEMM dependency."""

import argparse
import itertools
import json
import os
import subprocess
import tempfile
from pathlib import Path

import build
from model import require

HERE = Path(__file__).resolve().parent
USAGE = "python3 -BS row.py BUILD OUTPUT"


def flags(folder):
    cfg = json.loads((folder / "build.json").read_bytes())
    trace = (folder / "compiler.json").read_bytes()
    require(
        build.sha(trace) == cfg["compiler_trace"]
        and cfg["study"] == build.sha(build.registered()),
        "use an original local inventory build",
    )
    args = [a.replace("$HOME", str(Path.home())) for a in json.loads(trace)]
    selected = []
    for key, value in itertools.pairwise(args):
        if (
            key == "--target"
            or (key == "-L" and value.startswith("dependency="))
            or (key == "--extern" and value.startswith("gemm="))
            or (key == "-C" and value.startswith("linker="))
        ):
            selected.extend((key, value))
    require(
        selected.count("--extern") == 1
        and selected.count("--target") == 1
        and cfg["arch"] + "-unknown-linux-gnu" in selected,
        "missing target or dependency",
    )
    return selected


def compile_row(folder, output):
    source = (build.ROOT / "crates/burn/src/_matrix.rs").read_text()
    product = source[
        source.index("#[inline]\npub(crate) fn product") : source.index(
            "\n#[cfg(test)]"
        )
    ]
    command = [
        "rustc",
        "--edition=2024",
        "-Dwarnings",
        "-O",
        "--remap-path-prefix",
        f"{Path.home()}=/builder",
        *flags(folder),
        "-C",
        "strip=symbols",
    ]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        src = Path(tmp) / "row_standalone.rs"
        src.write_text((HERE / "row.rs").read_text() + "\n" + product)
        binary = Path(tmp) / "row"
        subprocess.run([*command, src, "-o", binary], check=True)
        prefix = os.fsencode(Path.home()) + b"/"
        require(len(prefix) >= 6, "home prefix")
        data = binary.read_bytes().replace(
            prefix, b"/" + b"f" * (len(prefix) - 2) + b"/"
        )
        require(prefix not in data and b"/home/" not in data, "unmapped path")
    with output.open("xb") as dst:
        dst.write(data)
    output.chmod(0o700)
    print(f"{build.sha(data)}  {output.name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("build", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    compile_row(args.build, args.output)
