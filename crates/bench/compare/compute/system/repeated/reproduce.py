"""Build the standalone synthetic probes from an offline Cargo library build.

Use only the local build's compiler-artifact messages and matching rustc.
"""

import argparse
import json
import subprocess
from pathlib import Path


def resolve(messages):
    """Support both a shared dependency folder and one build folder per crate."""
    selected = {}
    paths = set()
    for line in messages:
        item = json.loads(line)
        if item.get("reason") != "compiler-artifact":
            continue
        target = item["target"]["name"]
        for raw in item["filenames"]:
            path = Path(raw)
            if path.suffix not in {".so", ".rlib"}:
                continue
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.add(path.parent)
            if target not in {"arbolearn", "arbolearn_burn", "burn"}:
                continue
            if target == "arbolearn_burn" and set(item["features"]) != {
                "cpu",
                "cpu-fast",
            }:
                raise ValueError("Use the CPU-only library with cpu-fast.")
            if path.suffix == ".rlib" and selected.setdefault(target, path) != path:
                raise ValueError("Multiple library builds for " + target)
    if len(selected) != 3:
        raise ValueError("Expected arbolearn, arbolearn_burn and burn.")
    return selected, paths


def timing_source(probe, timing):
    common = probe[: probe.index("// Use the public parameter order.")]
    matrix = probe[probe.index("fn matrix(") : probe.index("fn case(")]
    return common + matrix + timing


def arguments(name, directory, selected, paths):
    flags = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Ccodegen-units=2",
        "-Cstrip=symbols",
        "--crate-name",
        name,
        "--crate-type",
        "bin",
    ]
    for p in sorted(paths):
        flags += ["-L", "dependency=" + str(p)]
    for key, p in sorted(selected.items()):
        flags += ["--extern", f"{key}={p}"]
    out = directory / name
    return flags + ["--emit", f"link={out},dep-info={out}.d", f"{out}.rs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", type=Path, help="JSONL from cargo build --lib")
    parser.add_argument(
        "new_directory", type=Path, help="New directory for two binaries"
    )
    args = parser.parse_args()
    with args.messages.open(encoding="utf-8") as f:
        selected, paths = resolve(f)
    base = Path(__file__).parent
    out = args.new_directory
    out.mkdir()
    probe = (base / "fixed.rs").read_text()
    timing = timing_source(probe, (base / "timing.rs").read_text())
    for name, source in [("fixed", probe), ("cost", timing)]:
        (out / f"{name}.rs").write_text(source)
        argv = arguments(name, out, selected, paths)
        (out / f"{name}.argv.json").write_text(json.dumps(argv, indent=2) + "\n")
        subprocess.run(argv, check=True)


if __name__ == "__main__":
    main()
