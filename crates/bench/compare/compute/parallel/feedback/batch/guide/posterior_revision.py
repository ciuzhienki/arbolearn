"""Recover the measured Rust sources in a disposable copy before hashing it."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GUIDE = Path("src/root/_posterior/guide.rs")
BOUNDS = Path("src/search/_bounds.rs")
TYPED = "5532a2cdbf90bc90b3dd6fea1d0de58d34e0fdbfd501987e6efcbb9afafafdbe"
ORIGINAL = "b5796f7e124dd2698585e35da914e4e11a99278f64f07734db3724c9d0a15f22"
PATCH = "182258978186180170411e188cc35a4f26b35ae95f2a397be18ff7e94ec4849b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(copy, *, with_guide=False):
    """Call only on copied inputs. Each caller checks the entire resulting inventory."""
    copy = copy.resolve()
    bounds = copy / BOUNDS
    if bounds.samefile(HERE.parents[7] / BOUNDS):
        raise ValueError("expected an isolated source copy")
    sys.path.insert(0, str(HERE.parents[3] / "width/screening/permanent"))
    from prior import restore as restore_solver

    added = restore_solver(copy)
    # Rust 1.91 needs this type hint. The workers used Rust 1.101.
    if sha(bounds) == TYPED:
        bounds.write_bytes(
            bounds.read_bytes().replace(b"let minus = |x: f64|", b"let minus = |x|")
        )
    if sha(bounds) != ORIGINAL:
        raise ValueError("unexpected bound calculation")
    if (copy / GUIDE).exists() != with_guide:
        patch = HERE / "guide.patch"
        if sha(patch) != PATCH:
            raise ValueError("changed guide patch")
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CEILING_DIRECTORIES"] = str(copy.parent)
        direction = [] if with_guide else ["--reverse"]
        subprocess.run(
            ["git", "apply", "--whitespace=error-all", *direction, patch],
            cwd=copy,
            env=env,
            check=True,
        )
    return added
