"""Build the two targeted CPU workers from one checked copy."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

from build import HERE, ROOT, models, sources

BYTES = """
impl Mdp {
    pub(crate) fn table_bytes(&self) -> usize {
        self.rows.iter().map(|row| {
            size_of_val(row) + size_of_val(row.legal.as_slice()) + size_of_val(row.actions.as_ref())
                + row.actions.iter().map(|b|size_of_val(b.as_slice())).sum::<usize>()
        }).sum()
    }
}
"""


def inputs():
    for path in ("new.rs", "repeat.py", "replication.md", "source.sha256"):
        yield f"{hashlib.sha256((HERE / path).read_bytes()).hexdigest()}  {path}\n"


def materialize(work):
    if "".join(inputs()) != (HERE / "repeat.sha256").read_text():
        raise ValueError("changed replication inputs")
    work.mkdir(parents=True)
    for name, data in sources():
        if name.startswith("src/"):
            path = work / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    root = work / "src"
    (root / "screen").mkdir()
    (root / "models.rs").write_text(models())
    for name in ("check.rs", "new.rs"):
        (root / "screen" / name).write_bytes((HERE / name).read_bytes())
    screen = (HERE / "screen.rs").read_text()
    changes = (
        ("mod check;", "mod check;\nmod new;"),
        (
            "black_box(env.sparse::<false>(gamma, TOL, limit)?);",
            "black_box(env.sparse::<false>(gamma, TOL, limit)?.0);",
        ),
        (
            "(32768 / (live * fanout * limit)).max(1)",
            "(131072 / (live * fanout * limit)).max(3)",
        ),
        (
            "for i in 0..12 {",
            "new::details(name, limit, &model, &base);\n        for i in 0..24 {",
        ),
        (
            'measure("ring", connected(256, true)?, 0.99, 1)',
            """measure("ring", connected(256, true)?, 0.99, 1)?;
    measure("service", new::service(false)?, 0.95, 2)?;
    measure("replace", new::service(true)?, 0.95, 2)?;
    measure("dense", new::dense()?, 0.65, 128)""",
        ),
    )
    for old, new in changes:
        if screen.count(old) != 1:
            raise ValueError("unexpected baseline")
        screen = screen.replace(old, new)
    (root / "screen.rs").write_text(screen)
    with (root / "rl/mdp/_lookahead.rs").open("a") as f:
        f.write("\n" + (HERE / "sparse.rs").read_text() + BYTES)
    with (root / "lib.rs").open("a") as f:
        f.write(
            "\n#[allow(dead_code)]\nmod screen;\nfn main(){screen::run().unwrap();}\n"
        )


def compile_worker(work, target):
    env = dict(os.environ, RAYON_NUM_THREADS="1", CARGO_PKG_RUST_VERSION="1.91")
    cmd = [
        "rustc",
        "--edition=2024",
        "--crate-name=arbolearn",
        '--cfg=feature="learning"',
        '--cfg=feature="rl"',
        "-O",
        "-Ccodegen-units=1",
        "-Cpanic=abort",
        "-Cstrip=symbols",
        f"--remap-path-prefix={ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
    ]
    if target == "arm":
        shim = work / "linker"
        shim.write_text('#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n')
        shim.chmod(0o700)
        env.update(
            ZIG_GLOBAL_CACHE_DIR=str(work / "zig"),
            ZIG_LOCAL_CACHE_DIR=str(work / "cache"),
        )
        cmd.extend(
            [
                "--target=aarch64-unknown-linux-gnu",
                f"-Clinker={shim}",
                "-Clinker-flavor=gcc",
            ]
        )
    subprocess.run([*cmd, "src/lib.rs", "-o", target], cwd=work, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--target", choices=["native", "arm", "both"], default="native")
    args = parser.parse_args()
    work = args.work.resolve()
    materialize(work)
    for target in ("native", "arm") if args.target == "both" else (args.target,):
        compile_worker(work, target)
