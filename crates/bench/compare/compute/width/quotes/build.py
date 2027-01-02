"""Compile one measured worker with the project's existing random stream."""

import argparse
import shutil
import subprocess
from pathlib import Path

from diagram import HERE, LAYOUTS, ROOT, plan


def prepare(work, test):
    source = work / "source"
    source.mkdir(parents=True, exist_ok=True)
    for name in ("main.rs", "solver.rs"):
        shutil.copyfile(HERE / name, source / name)
    for name in ("rng.rs", "rng/_stratified.rs", "rng/_quantile.rs"):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "src" / name, source / name)
    (source / "tables.rs").write_text("".join(plan(k).render(k) for k in LAYOUTS))
    flags = [
        "--edition=2024",
        "--crate-name",
        "quotes",
        "-O",
        "-C",
        "strip=symbols",
        "-Dwarnings",
        "main.rs",
    ]
    if test:
        flags.append("--test")
        subprocess.run(
            ["clippy-driver", *flags, "--emit", "metadata"], cwd=source, check=True
        )
    binary = work / ("unit" if test else "quotes-run")
    subprocess.run(["rustc", *flags, "-o", str(binary)], cwd=source, check=True)
    if test:
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    opt = cli.parse_args()
    prepare(opt.work.resolve(), opt.check)
