"""Prepare the historical control workers for the two A16 studies."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

TRAINING = Path("bench/compare/training")
PATCH = Path(__file__).resolve().with_name("controls.patch")
SOURCE = {
    "control_profiling.py": "f3a7125d8988ab980ca792c774e38424e73f4cf0a580d893af3e289372d071fc",
    "control_config.py": "5ec8c984ec5837e526442a7e9d408b69782f462d39a3c0abd1206a97084ec2fa",
    "control.py": "d256f0f444e36cd4637e84590aa1cc076e98c2f0b60de75bf065e8c5bc9b010e",
    "control_profile.py": "2ae22af334f387e08947ad8a2c8e4bcb0a1fcc2d3251872000f2a3eb1f615de0",
    "control_jax.py": "c3f459146a4571e42371b49aa535230f878c4a5e7338f3c2daeb24ac391c17e4",
}


def stage_controls(root):
    copy_controls(root)
    check_controls(root)


def copy_controls(root):
    for folder in (TRAINING, Path("device/bench")):
        for src in folder.rglob("*.py"):
            dst = root / src
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    # Revert the new memory request only in the private tree. Match all five worker files by content before any study-specific patches are applied.
    current = root / TRAINING / "control_jax.py"
    if hashlib.sha256(current.read_bytes()).hexdigest() != SOURCE[current.name]:
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", PATCH],
            cwd=root,
            check=True,
            stdout=sys.stderr,
        )


def check_controls(root):
    for name, expected in SOURCE.items():
        if (
            hashlib.sha256((root / TRAINING / name).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(f"unexpected {name} revision")
