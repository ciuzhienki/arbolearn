# usage: python3 -BS build.py --work DIR --paired-rsp FILE
"""Construct one-step probes from the same two source images as the paired worker."""

import argparse
import json
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACKING = HERE.parent / "tracking"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one copy of {old!r}")
    return text.replace(old, new)


def function(text, name):
    marker = f"fn {name}("
    if text.count(marker) != 1:
        raise ValueError(name)
    start = text.index(marker)
    return text[text.rindex("#[cfg_attr(", 0, start) : text.index("\n}", start) + 2]


def dispatch(text, name):
    source = replace(text, "fn general(", f"fn {name}(")
    source = replace(source, "action = select(", "action = read_mass(")
    if "mask::choose(" in source:
        source = replace(source, "mask::choose(", "mask::read_mass(")
    return source


def observe(text, name, result, value):
    # Store the denominator in the unused error plane after the last comparison.
    source = replace(function(text, name), f"fn {name}(", "fn read_mass(")
    anchor = f"{result}\n"
    return replace(source, anchor, f"scores[row + d.b] = {value};\n{anchor}")


def prepare(base, old, new):
    k = base / "kernel"
    k.mkdir()
    for name in (
        "backup",
        "backup/completion",
        "expectation",
        "halving",
        "index",
        "mask",
        "policy",
        "precise",
        "rank",
        "revalue/layout",
        "steps",
        "tilt",
        "tracking",
    ):
        rel = Path("kernel") / f"{name}.rs"
        (base / rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(new / rel, base / rel)
    (base / "returns").mkdir()
    shutil.copyfile(new / "returns/pair.rs", base / "returns/pair.rs")
    module = (new / "kernel.rs").read_text()
    for item in ("single", "model", "prior", "revalue"):
        module = replace(module, f"pub(crate) mod {item};", "")
    module = replace(
        module,
        '#[cfg(feature = "cuda")]\npub(crate) mod warp;',
        "pub(crate) mod revalue { use super::*; pub(crate) mod layout; }",
    )
    (base / "kernel.rs").write_text(
        replace(module, "mod policy;", "pub(crate) mod policy;")
    )
    shutil.copyfile(HERE / "step.rs", k / "step.rs")
    original = (old / "kernel/policy.rs").read_text()
    current = (k / "policy.rs").read_text()
    if function(original, "select") != function(current, "select"):
        raise ValueError("The reference selector changed")
    old_dispatch = function(original, "general")
    code = [
        current,
        replace(old_dispatch, "fn general(", "fn original("),
        dispatch(old_dispatch, "observe_old"),
        dispatch(function(current, "general"), "observe_new"),
        observe(original, "select", "action", "normalizer"),
        '#[path="step.rs"] pub(crate) mod step;',
    ]
    (k / "policy.rs").write_text("\n".join(code))
    mask = (k / "mask.rs").read_text()
    (k / "mask.rs").write_text(mask + "\n" + observe(mask, "choose", "winner", "mass"))
    (base / "main.rs").write_text("""#![allow(dead_code, unused_imports)]
mod plan { pub const PARENTS:usize=12;pub const HEADER:usize=13; }
mod returns{pub mod pair;}
mod kernel;

fn main(){
 let args=std::env::args().skip(1).collect::<Vec<_>>();
 assert!(args.is_empty() || args==["--check"]);
 kernel::policy::step::check(!args.is_empty());
}
""")


def build(work, rsp):
    paired = runpy.run_path(str(TRACKING / "build.py"))
    if paired["identity"](rsp.read_text().splitlines(), True, False) != json.loads(
        rsp.with_suffix(".json").read_text()
    ):
        raise ValueError("Expected the frozen candidate and original CUDA pair")
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        base = Path(folder)
        old, new = paired["sources"](paired["ROOT"], base)
        prepare(base, old, new)
        command = [
            "rustc",
            "--edition=2024",
            "--cfg",
            'feature="cuda"',
            "--crate-name",
            "step",
            "--crate-type=bin",
            "-Copt-level=1",
            "-Cdebuginfo=0",
            "-Ccodegen-units=1",
            "-Cstrip=symbols",
            f"--remap-path-prefix={Path.home()}=/build",
            f"--remap-path-prefix={Path.cwd()}=/workspace",
            f"--remap-path-prefix={base}=/step",
            f"@{rsp}",
            base / "main.rs",
            "-o",
            work / "check",
        ]
        subprocess.run(
            command,
            check=True,
            env=os.environ | {"TMPDIR": folder, "RAYON_NUM_THREADS": "1"},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--paired-rsp", type=Path, required=True)
    options = cli.parse_args()
    build(options.work, options.paired_rsp.resolve())
