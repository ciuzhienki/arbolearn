"""Stage a disposable source tree for the two live Adam builds. No Cargo calls."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workspace"))
from prepare import ARCHIVED, FEATURES, WORKER, apply, copy_source, source_hashes
from study import ROOT, digest


def stage(work):
    work.mkdir()
    copy_source(work)
    source_hashes(work, "baseline")
    if digest(work / WORKER) != ARCHIVED:
        apply(work, "score")
    for folder in (
        "device/bench",
        "bench/compare/training",
        "bench/compare/tests/q_control",
    ):
        for path in (ROOT / folder).rglob("*.py"):
            dest = work / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    # ScorePolicy changed only the context around the removed DQN import.
    dqn = work / "burn/src/dqn.rs"
    if (
        digest(dqn)
        == "89d0daf525d4aef6b0bce33b3d54850de4344dda44cf67ad4d95e07c47bebb9c"
    ):
        patch = HERE / "live.patch"
        if (
            digest(patch)
            != "0d2fa4f5bbaee54f55c635dd7f55d7b32886b91f7dfbd4460a58a0a95629e7c5"
        ):
            raise ValueError("unexpected live Adam overlay")
        old = patch.read_bytes()
        anchor = b"+++ b/burn/src/dqn.rs\n@@ -5,7 +5,6 @@\n"
        start = old.index(anchor) + len(anchor)
        end = old.index(b"@@ ", start)
        lines = dqn.read_bytes().splitlines(keepends=True)[4:11]
        deletion = b"use burn::optim::ModuleOptimizer;\n"
        context = b"".join(
            (b"-" if line == deletion else b" ") + line for line in lines
        )
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
            cwd=work,
            input=old[:start] + context + old[end:],
            check=True,
        )
        if (
            digest(dqn)
            != "8148e7583a71811c55a59bfb791d4a4a877f664d4ad486a35ab4576a6d86f592"
        ):
            raise ValueError("unexpected staged DQN source")
    else:
        apply(work, str(HERE / "live"))
    (work / "features.txt").write_text(FEATURES + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path, help="new source directory")
    stage(cli.parse_args().work.resolve())
