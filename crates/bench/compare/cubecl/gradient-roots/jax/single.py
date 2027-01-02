"""Pass a single synchronized group to the unchanged static JAX worker."""

import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

TRAINING = Path("bench/compare/training")
PATCH = Path(__file__).resolve().with_name("single.patch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace.controls import stage_controls


def stage(root):
    stage_controls(root)
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", PATCH],
        cwd=root,
        check=True,
        stdout=sys.stderr,
    )


if __name__ == "__main__":
    driver = Path(sys.argv[1])
    if driver.parent != TRAINING or driver.name not in (
        "control.py",
        "control_profile.py",
    ):
        raise ValueError("expected the staged control or profile driver")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        stage(root)
        sys.path[0] = str(root / TRAINING)
        sys.argv = sys.argv[1:]
        runpy.run_path(str(root / driver), run_name="__main__")
