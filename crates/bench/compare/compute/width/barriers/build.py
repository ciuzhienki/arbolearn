"""Replace only the private worker's root phase generator."""

import argparse
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, *, arm=False, check=False):
    spec = importlib.util.spec_from_file_location(
        "panel", HERE.parent / "prediction/build.py"
    )
    panel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(panel)
    panel.HERE = HERE
    worker = panel.substitute(
        panel.worker(),
        [
            ("vote::{Method, select}", "cuts::{Method, select}"),
            ('Withdraw, "T16"', 'Balanced, "T16"'),
            ('Withdraw, "T4"', 'Balanced, "T4"'),
            ('Multiple, "T16"', 'Reciprocal, "T16"'),
            ('Multiple, "T4"', 'Reciprocal, "T4"'),
            ("Method::One", "Method::Halving"),
        ],
    )

    def patch(folder, source):
        src = folder / "src"
        shutil.copytree(source / "src", src)
        shutil.copyfile(HERE / "cuts.rs", src / "cuts.rs")
        with (src / "lib.rs").open("a") as output:
            output.write("\npub mod cuts;\n")
        panel.change(
            src / "search/_root.rs",
            ("use crate::alloc::phases;", "use crate::cuts::phases;"),
        )

    panel.instrument = patch
    panel.worker = lambda: worker
    panel.build(work, arm=arm, check=check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--arm", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build(args.work, arm=args.arm, check=args.check)
