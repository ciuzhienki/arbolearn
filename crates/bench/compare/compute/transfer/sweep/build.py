"""Compile the screened method in an isolated copy of Arbolearn."""

import argparse
import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def source_inventory():
    return (HERE / "source.sha256").read_text().splitlines()


def sources():
    for line in source_inventory():
        digest, name = line.split("  ")
        if not name.startswith(("src/", "bench/", "crates/envs/src/")) or ".." in name:
            raise ValueError("unrecognized source path")
        data = (ROOT / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"changed source {name}")
        yield name, data


def models():
    lake = (ROOT / "crates/envs/src/grid.rs").read_text()
    tasks = (ROOT / "bench/examples/priorities.rs").read_text()
    return (
        lake[lake.index("fn directions(") : lake.index("    /// One S, at least one G")]
        + "}\n"
        + tasks[tasks.index("fn chain(") : tasks.index("struct Run {")]
    )


def build(work):
    work.mkdir(parents=True)
    for name, data in sources():
        if name.startswith("src/"):
            path = work / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    root = work / "src"
    (root / "screen").mkdir()
    (root / "models.rs").write_text(models())
    for source, target in [
        ("check.rs", "screen/check.rs"),
        ("screen.rs", "screen.rs"),
        ("sparse.rs", "rl/mdp/_lookahead/sparse.rs"),
    ]:
        (root / target).write_bytes((HERE / source).read_bytes())
    with (root / "rl/mdp/_lookahead.rs").open("a") as f:
        f.write('\ninclude!("_lookahead/sparse.rs");\n')
    with (root / "lib.rs").open("a") as f:
        f.write(
            "\n#[allow(dead_code)]\nmod screen;\nfn main(){screen::run().unwrap();}\n"
        )
    cmd = [
        "rustc",
        "--edition",
        "2024",
        "--crate-name",
        "arbolearn",
        "--cfg",
        'feature="learning"',
        "--cfg",
        'feature="rl"',
        "-C",
        "opt-level=3",
        "-C",
        "codegen-units=1",
        "-C",
        "panic=abort",
        "-C",
        "strip=symbols",
        "src/lib.rs",
        "-o",
        "worker",
    ]
    subprocess.run(cmd, cwd=work, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    build(parser.parse_args().work.resolve())
