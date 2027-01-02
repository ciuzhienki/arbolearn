"""Build the measured kernels and their original entry points in one temporary tree."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "propagation"))

from build import CATALOG, DEVICE, ROOT, inputs, require, sha, signature

BEFORE = "1c57e9745123cfc23a2a6cc311c6c1191606e46960c50b21b15e693ad73d71f0"
AFTER = "8b6be21a6a3bb36f3abb522ed63a7692c2433a3b45a860fb5e3fad2e2e698f29"
CHANGE = "84b79c8ad9b1601088df6127d97b1b6223c8d7096905a241afcb60a1158b24a9"
BASE = "15a043c0f329cd056b9928ab66fd1d8eb47fc8b182549dff3ff2648a475c6f17"
CONTROL = "52cf2101629c1f699bc1567d9a06ac64c60b1709a8e7f200457c862dd9074522"
FIXED = "eece1d2ddd9074dfdd679b9327a5959eec1da25696f7b8f854f7cacd14668cb6"
ADDED = DEVICE / "kernel/rows.rs"
ENTRY = {
    "kernel/steps.rs": "search",
    "kernel/revalue/pass.rs": "update",
    "cuda/targets/search.rs": "labels",
}


def prepare(tree):
    patch = (CATALOG / "spread.patch").read_bytes()
    index = (CATALOG / "spread-code.sha256").read_bytes()
    require(sha(patch) == CHANGE and sha(index) == AFTER, "changed patch or inventory")
    paths = {Path(line[66:]) for line in index.decode().splitlines()}
    files = inputs()
    tree.mkdir(parents=True)
    for name in sorted(files):
        source = ROOT / name
        require(source.is_file() and not source.is_symlink(), f"missing {name}")
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, tree / name)

    control = (HERE / "control.patch").read_bytes()
    require(sha(control) == CONTROL, "changed status fix")

    def apply(delta, *direction):
        subprocess.run(
            ["git", "apply", *direction, "-"],
            input=delta,
            cwd=tree,
            check=True,
            env={
                "PATH": os.environ.get("PATH", os.defpath),
                "GIT_CEILING_DIRECTORIES": str(tree.resolve().parent),
            },
        )

    if ADDED in files:
        require(signature(tree, paths) == AFTER, "mixed row mapping")
        apply(patch, "--reverse")
    elif signature(tree, files) == FIXED:
        apply(control, "--reverse")
    require(not (tree / ADDED).exists(), "unexpected extra module")
    require(signature(tree, paths - {ADDED}) == BEFORE, "mixed reference")
    require(signature(tree, files - {ADDED}) == BASE, "export the measured sources")
    apply(control)
    require(signature(tree, files - {ADDED}) == FIXED, "unexpected control")
    prior = {}
    for source, name in ENTRY.items():
        text = (tree / DEVICE / source).read_text()
        opening = text.index(f"fn {name}(" if name != "labels" else "fn labels<F:")
        first = text.rindex("#[cube(launch)]", 0, opening)
        last = text.index("\n}", opening) + 2
        prior[source] = text[first:last].replace(f"fn {name}", f"fn previous_{name}", 1)
    apply(control, "--reverse")
    apply(patch)
    require(signature(tree, paths) == AFTER, "cannot reproduce candidate")
    return prior


def inject(directory, prior):
    def replace(name, old, new):
        path = directory / name
        text = path.read_text()
        require(text.count(old) == 1, f"changed {name}")
        path.write_text(text.replace(old, new))

    for name, old in prior.items():
        with (directory / name).open("a") as out:
            out.write("\n" + old + "\n")
    for name in ["kernel.rs", "kernel/single.rs"]:
        replace(
            name, "{report_roots, search};", "{previous_search, report_roots, search};"
        )
    replace(
        "kernel/revalue.rs", "use pass::update;", "use pass::{previous_update, update};"
    )
    replace("cuda.rs", "mod batched;", "mod batched;\npub mod choice;")
    replace("cuda.rs", "= traversal(c, self.rows);", "= choice::launch(c, self.rows);")
    for prefix in ["kernel::single::", "kernel::"]:
        old = prefix + "search::launch"
        replace(
            "cuda.rs",
            old,
            f"if choice::original() {{ {prefix}previous_search::launch }} else {{ {old} }}",
        )
    for label in ["ranked", "snapshot", "project"]:
        name = f"cuda/targets/search/{label}.rs"
        replace(name, "crate::cuda::traversal(", "crate::cuda::choice::launch(")
        if label == "project":
            new, old = "labels::launch::<F>", "super::previous_labels::launch::<F>"
        else:
            new, old = "revalue::update::launch", "revalue::previous_update::launch"
        replace(
            name,
            new + "(",
            f"let launch = if crate::cuda::choice::original() {{ {old} }} else {{ {new} }};\nlaunch(",
        )
    shutil.copyfile(HERE / "driver/choice.rs", directory / "cuda/choice.rs")
    with (directory / "cuda/targets.rs").open("a") as out:
        out.write("\n" + (HERE / "driver/snapshot.rs").read_text())
    with (directory / "cuda/targets/search.rs").open("a") as out:
        out.write("\n" + (HERE / "driver/work.rs").read_text())
    dest = directory / "bin/spread"
    dest.mkdir(parents=True)
    for path in sorted((HERE / "driver").glob("*.rs")):
        if path.name not in ("choice.rs", "snapshot.rs", "work.rs"):
            shutil.copyfile(path, dest / path.name)


def build(work, stage_only):
    tree = work / "source"
    prior = prepare(tree)
    inject(tree / DEVICE, prior)
    files = [p.relative_to(tree) for p in tree.rglob("*") if p.is_file()]
    receipt = signature(tree, files)
    require(
        receipt == "6628ae0a9bb88320e65e8e91fdf628b874bdec58ac9da12d16fa7be1b0a0f399",
        "staged sources changed",
    )
    print(len(files), receipt, flush=True)
    if stage_only:
        return
    target = Path(os.environ.get("CARGO_TARGET_DIR", work / "target")).resolve()
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--features",
            "cuda",
            "--manifest-path",
            str(tree / "crates/device/Cargo.toml"),
            "--bin",
            "spread",
            "--target-dir",
            str(target),
        ],
        check=True,
    )
    program = work / "spread"
    with (target / "release/spread").open("rb") as src, program.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    program.chmod(0o755)
    print(sha(program.read_bytes()), program.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    build(args.work.resolve(), args.stage_only)
