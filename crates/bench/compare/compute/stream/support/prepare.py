# usage: python3 -BS prepare.py DIRECTORY
"""Stage the logged sampler and collect the local crate inputs from Rust dep-info."""

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))

from build import AVERAGE, BURN, HERE, ROOT, stage
from choice.prepare import MEMORY
from records import manifest, require, verify

CHOICE = HERE / "choice"
TARGETS = {
    "arbolearn",
    "arbolearn_burn",
    "arbolearn_device",
    "arbolearn_envs",
    "arbolearn_validation",
    "q_stream",
}


def insert(data, old, new):
    require(data.count(old) == 1, "incompatible Burn source")
    return data.replace(old, new)


def private_files():
    worker = (CHOICE / "worker.rs").read_text()
    models = worker[worker.index("fn ns(") : worker.index("fn evaluate(")]
    source = (HERE / "mod.rs").read_text()
    source = insert(
        source, "let data = Problem::new(Spec {", "let data = Problem::logged(Spec {"
    )
    source = insert(source, "Task::Lake => 44,", "Task::Lake => 11,")
    source = insert(source, "Task::Inventory => 55,", "Task::Inventory => 13,")
    return {
        "q_control/problem.rs": (BURN / "bench/q_control/problem.rs").read_text()
        + "\n"
        + (DIR / "logged.rs").read_text(),
        "stream/average.rs": AVERAGE.read_text() + MEMORY,
        "stream/mod.rs": source + "\nmod biased;\n",
        "stream/biased/mod.rs": (DIR / "worker.rs").read_text(),
        "stream/biased/support.rs": (DIR / "support.rs").read_text(),
        "stream/biased/models.rs": models,
        "stream/biased/selector.rs": (CHOICE / "selector.rs").read_text(),
    }


def original(staged):
    aliases = {
        "bench/q_stream.rs": BURN / "bench/q_control.rs",
        "bench/stream/mod.rs": HERE / "mod.rs",
        "bench/stream/average.rs": AVERAGE,
        "bench/stream/window.rs": HERE / "window.rs",
        "bench/stream/biased/mod.rs": DIR / "worker.rs",
        "bench/stream/biased/support.rs": DIR / "support.rs",
        "bench/stream/biased/models.rs": CHOICE / "worker.rs",
        "bench/stream/biased/selector.rs": CHOICE / "selector.rs",
    }
    return aliases.get(str(staged), BURN / staged)


def inventory(rows, folder):
    paths = {
        BURN / "Cargo.lock",
        DIR / "logged.rs",
        DIR / "prepare.py",
        CHOICE / "prepare.py",
        HERE / "build.py",
    }
    seen = set()
    for row in rows:
        name = row.get("target", {}).get("name")
        if name not in TARGETS or row["reason"] != "compiler-artifact":
            continue
        crate = Path(row["manifest_path"]).resolve().parent
        require(
            crate == folder or crate == ROOT or crate.parent == ROOT / "crates",
            "unexpected local crate",
        )
        paths.add((BURN if crate == folder else crate) / "Cargo.toml")
        binary = Path(row["filenames"][0])
        dependencies = binary.with_name(binary.stem.removeprefix("lib") + ".d")
        line = dependencies.read_text().splitlines()[0]
        for entry in shlex.split(line.split(": ", 1)[1]):
            path = (crate / entry).resolve(strict=True)
            if path.is_relative_to(folder):
                path = original(path.relative_to(folder))
            paths.add(path)
        seen.add(name)
    require(seen == TARGETS, f"unexpected target set {sorted(seen)}")
    names = sorted(str(path.relative_to(ROOT)) for path in paths)
    return manifest(ROOT, names)


def prepare(folder, discover):
    if not discover:
        verify(DIR / "rust.sha256", ROOT)
    stage(folder)
    extras = private_files()
    for name, content in extras.items():
        target = folder / "bench" / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(content)
    raw = subprocess.check_output(
        [
            "cargo",
            "test",
            "--manifest-path",
            folder / "Cargo.toml",
            "--release",
            "--offline",
            "--locked",
            "--features",
            "cpu-fast,mlp-plan",
            "--example",
            "q_stream",
            "--no-run",
            "--message-format=json-render-diagnostics",
        ]
    )
    rows = list(map(json.loads, raw.splitlines()))
    [program] = [
        Path(row["executable"])
        for row in rows
        if row.get("executable") and row["target"]["name"] == "q_stream"
    ]
    shutil.copy2(program, folder / "worker")
    require(
        extras == private_files()
        and all(
            (folder / "bench" / name).read_text() == content
            for name, content in extras.items()
        ),
        "changed input while compiling",
    )
    sources = inventory(rows, folder)
    require(
        discover or sources == (DIR / "rust.sha256").read_text(),
        "changed compiler inputs",
    )
    (folder / "inputs.sha256").write_text(sources)
    (folder / "build.sha256").write_text(manifest(folder, ["inputs.sha256", "worker"]))
    print(f"Checked {len(sources.splitlines())} local build inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--discover",
        action="store_true",
        help="enumerate the local sources before the first freeze",
    )
    args = parser.parse_args()
    prepare(args.directory.resolve(), args.discover)
