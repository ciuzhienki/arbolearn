"""Rebuild the first experiment, or apply the registered solver and timing correction."""
# usage: python3 -BS compile.py OUT [--first] [--arm-linker PATH] [--library DIR]

import argparse
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

from solver_revision import HERE, ROOT, restore, sha


def revise(work, library, stage):
    helper = stage(work, library)
    clock = work / "clock.rs"
    helper.rewrite(
        clock,
        """    let mut times = Vec::with_capacity(10);
    for arm in layout.bytes().chain(layout.bytes().rev()) {""",
        """    let mut times = Vec::with_capacity(90);
    for pair in 0..9 {
        let group=ORDERS[(index + usize::from(panel == "b") + pair) % ORDERS.len()];
        for arm in group.bytes().chain(group.bytes().rev()) {""",
    )
    helper.rewrite(
        clock,
        "    let (m, n) = meter::draw(case, seed)?;",
        "    }\n    let (m, n) = meter::draw(case, seed)?;",
    )
    inventory = work / "sources.sha256"
    lines = inventory.read_text().splitlines()
    for name in ("compile.py", "repair.patch", "solver_revision.py", "variants.sha256"):
        path = HERE / name
        lines.append(f"{sha(path)}  {path.relative_to(ROOT)}")
    lines.sort(key=lambda s: s.split("  ")[1])
    inventory.write_text("".join(f"{line}\n" for line in lines))
    print("revised inventory", sha(inventory), "driver", sha(clock), flush=True)
    return helper


def build(work, source, linker, first):
    # Reuse the full earlier build recipe without changing its file list, compiler options or the historical driver.
    sys.path.insert(0, str(HERE.parent))
    spec = importlib.util.spec_from_file_location("first", HERE.parent / "build.py")
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp).resolve()
        shutil.copytree(source / "src", library / "src")
        restore(library, "first" if first else "second")
        if not first:
            stage = recipe.stage
            recipe.stage = lambda path, tree: revise(path, tree, stage)
            recipe.restore = restore
        recipe.build(work, library, linker)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--library", type=Path, default=ROOT)
    cli.add_argument("--arm-linker", type=Path)
    cli.add_argument("--first", action="store_true")
    args = cli.parse_args()
    build(args.work.resolve(), args.library.resolve(), args.arm_linker, args.first)
