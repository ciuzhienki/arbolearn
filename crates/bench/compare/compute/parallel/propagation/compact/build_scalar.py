"""Use the frozen dual-path harness with the smaller repair kernel."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import build as paired

AFTER = "a181627fcb01f32ce1809995a0718bb7291ffec720d61cdd465b7f815e5a1086"
CHANGE = "6dd1947df7e57ec6dad5ef2cc60547a28b26934d58c926b24b8a9b6cfb126bb0"


def build(work, stage_only, original):
    """Give the original builder either checked revision under its fixed input names."""
    marker = (paired.CATALOG / "traces-code.sha256").read_bytes()
    patch = (paired.CATALOG / "traces.patch").read_bytes()
    paired.require(paired.sha(marker) == AFTER, "wrong scalar inventory")
    paired.require(paired.sha(patch) == CHANGE, "wrong scalar patch")
    changed = [Path(line[66:]) for line in marker.decode().splitlines()]
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        copy = Path(folder)
        if original:
            # A user on the scalar revision may also want to rerun the initial trial.
            if paired.signature(paired.ROOT, changed) == AFTER:
                for file in paired.inputs():
                    src = paired.ROOT / file
                    paired.require(not src.is_symlink(), f"unexpected link {file}")
                    (copy / file).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, copy / file)
                subprocess.run(
                    ["git", "apply", "--reverse", "-"],
                    cwd=copy,
                    input=patch,
                    check=True,
                    env={
                        "PATH": os.environ.get("PATH", os.defpath),
                        "GIT_CEILING_DIRECTORIES": str(work),
                    },
                )
                paired.ROOT = copy
        else:
            # This process builds one executable. Only the revision inputs
            # change. The original still verifies the same 837 base files.
            (copy / "propagation-code.sha256").write_bytes(marker)
            paired.CATALOG = copy
            paired.PATCH = copy / "traces.patch"
            paired.PATCH.write_bytes(patch)
            paired.CHANGE = CHANGE
            paired.AFTER = AFTER
        paired.build(work, stage_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    build(args.work.resolve(), args.stage_only, args.original)
