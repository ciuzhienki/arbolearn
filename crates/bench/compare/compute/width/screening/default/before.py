"""Restore the pre-selection scorer only inside a disposable source tree."""

import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOOK = Path("src/rl/mdp/_lookahead.rs")
ORIGINAL = "17db6eae79f042d7994ffed67651ef16485c668a1c55f6adb0d19d6045f8282c"
CHANGE = "3575f9d12ba7ca09e4ab6212d760aab805a98aef062f79af3ad47f7834a0e722"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(copy):
    copy = copy.resolve()
    path = copy / LOOK
    if path.samefile(HERE.parents[6] / LOOK) or path.resolve() != path:
        raise ValueError("need a disposable source tree")
    if sha(path) != ORIGINAL:
        patch = HERE / "default.patch"
        if sha(patch) != CHANGE:
            raise ValueError("changed solver patch")
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CEILING_DIRECTORIES"] = str(copy.parent)
        subprocess.run(
            ["git", "apply", "--whitespace=error-all", "--reverse", patch],
            cwd=copy,
            env=env,
            check=True,
        )
    if sha(path) != ORIGINAL:
        raise ValueError("unexpected solver revision")
