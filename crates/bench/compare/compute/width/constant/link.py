"""Attach one measurement driver to the two prebuilt production libraries."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"changed input {path.name}")
    return data.decode()


def source(root, work):
    opening = root / "bench/compare/compute/width/opening"
    game = checked(
        opening / "games.rs",
        "094c88ab5fee51bc8ed7d64aeea72a1328fb3985a565217e0523673904f472cf",
    )
    matches = checked(
        opening / "matches.rs",
        "7e13a9b149ddc2b27be374714a028686f28edfbe769a04187628e86ac4071829",
    )
    start = matches.index("fn mix(")
    (work / "mix.rs").write_text(matches[start : matches.index("fn play(", start)])
    (work / "collector.rs").write_bytes((HERE / "collector.rs").read_bytes())
    for path in ("../../../src/othello/board.rs", "../../../../../src/_testing/hex.rs"):
        resolved = (opening / path).resolve(strict=True)
        game = game.replace(
            json.dumps(path), json.dumps(str(resolved), ensure_ascii=False)
        )
    edits = [
        (
            "mod board;",
            '#[allow(dead_code, reason = "Unused rollout helpers.")] mod board;',
            1,
        ),
        ("-> (u64, u64)", "-> (u64, u64, u64, u64, u64)", 2),
        (
            "while current.outcome()",
            "let (mut visits,mut nodes)=(0,0); while current.outcome()",
            1,
        ),
        (
            "current.play(action);",
            "visits += search.outcome().visits().1; nodes += search.outcome().node_count() as u64; current.play(action);",
            1,
        ),
        ("to_bits(), leaf.rows)", "to_bits(), 0, leaf.rows, visits, nodes)", 1),
    ]
    for old, new, count in edits:
        if game.count(old) != count:
            raise ValueError("unexpected game adapter")
        game = game.replace(old, new)
    (work / "games.rs").write_text(game + "\n" + (HERE / "paid.rs").read_text())


def link(root, out, work, target, linker):
    source(root, work)
    flags = [
        "rustc",
        "--edition=2024",
        "-Copt-level=3",
        "-Cstrip=symbols",
        f"--remap-path-prefix={Path.home()}=/build",
        f"--remap-path-prefix={root}=.",
        f"--remap-path-prefix={work}=adapter",
    ]
    if target:
        flags += ["--target", target]
    if linker:
        flags += [f"-Clinker={linker}", "-Clinker-flavor=gcc"]
    externs = []
    for name, role in [("reference_games", "control"), ("new_games", "proposal")]:
        lib = out / f"lib{role}.rlib"
        (work / f"libarbolearn-{role}.rlib").symlink_to(lib)
        adapter = work / f"lib{name}.rlib"
        subprocess.run(
            [
                *flags,
                "--crate-type=rlib",
                "--crate-name",
                name,
                "--extern",
                f"arbolearn={lib}",
                "games.rs",
                "-o",
                adapter,
            ],
            check=True,
            cwd=work,
        )
        externs.extend(["--extern", f"{name}={adapter}"])
    subprocess.run(
        [
            *flags,
            "collector.rs",
            *externs,
            "-L",
            f"dependency={work}",
            "-o",
            out / "collector",
        ],
        check=True,
        cwd=work,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--target")
    p.add_argument("--linker", type=Path)
    args = p.parse_args()
    out = args.work.resolve(strict=True)
    if (out / "collector").exists():
        p.error("output already exists")
    with tempfile.TemporaryDirectory(dir=out) as temp:
        link(
            args.root.resolve(),
            out,
            Path(temp),
            args.target,
            args.linker and args.linker.resolve(),
        )
