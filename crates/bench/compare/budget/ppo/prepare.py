"""Stage the two opt-in PPO examples outside the source tree."""

import argparse
import json
import re
from pathlib import Path
from shutil import copyfile, copytree

HERE = Path(__file__).resolve().parent
BURN = HERE.parents[4] / "crates/burn"


def environment(task):
    # Borrow the simulator itself. The experiment adds Clone to Queue to take two independent continuations of the reset without copying any dynamics.
    name, traits = {
        "dispatch": ("Queue", "Clone, Default"),
        "reach": ("View", "Clone, Copy, Debug"),
    }[task]
    source = (BURN / "examples" / f"{task}.rs").read_text(encoding="utf-8")
    start = f"struct {name} {{"
    end = "\nfn score("
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError(f"check changed environment in {task}.rs")
    body = source[source.index(start) : source.index(end)]
    return f"#[derive({traits})]\n{body.rstrip()}\n"


def prepare(dest):
    # Use the same lockfile, features, and profiles. The local dependencies remain in the checkout. Refuse to overwrite an existing crate.
    dest.mkdir(parents=True)
    for folder in ("src", "examples", "bench"):
        copytree(BURN / folder, dest / folder)
    copyfile(BURN / "Cargo.lock", dest / "Cargo.lock")
    manifest = (BURN / "Cargo.toml").read_text(encoding="utf-8")
    manifest = re.sub(
        r'path = "(\.\.(?:/[\w.-]+)*)"',
        lambda m: (
            "path = "
            + json.dumps((BURN / m[1]).resolve().as_posix(), ensure_ascii=False)
        ),
        manifest,
    )
    (dest / "Cargo.toml").write_text(manifest, encoding="utf-8")
    examples = dest / "examples"
    support = examples / "pfit"
    support.mkdir()
    copyfile(HERE / "pfit.rs", support / "mod.rs")
    for task in ("dispatch", "reach"):
        (support / f"{task}_env.rs").write_text(environment(task), encoding="utf-8")
        copyfile(HERE / f"{task}.rs", examples / f"pfit_{task}.rs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
