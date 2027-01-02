"""Choose a recorded solver in an independent scratch copy, never in the checkout."""
# usage: python3 -BS solver_revision.py DIRECTORY dense|first|second

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[7]
LOOK = Path("src/rl/mdp/_lookahead.rs")
FILES = (
    LOOK,
    LOOK.with_suffix("") / "_rivals.rs",
    LOOK.with_suffix("") / "_rivals/_tests.rs",
)
VERSIONS = ("dense", "first", "second")
STEPS = (
    (
        HERE.parent / "default.patch",
        "3575f9d12ba7ca09e4ab6212d760aab805a98aef062f79af3ad47f7834a0e722",
    ),
    (
        HERE / "repair.patch",
        "c7ef9a9249e8c8ecd65470f4f221dfefec117fefc9b4723e76dcbe53bcc399b8",
    ),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    lines = (HERE / "variants.sha256").read_text().splitlines()
    rows = {}
    for name in VERSIONS:
        checks = []
        for p in FILES:
            digest, rel = lines.pop(0).split("  ")
            if rel != str(Path(name) / p):
                raise ValueError("unexpected variant")
            checks.append(digest)
        rows[tuple(checks)] = name
    if lines or len(rows) != len(VERSIONS):
        raise ValueError("incomplete variant hashes")
    return rows


def revision(copy):
    found = tuple(sha(copy / f) for f in FILES)
    return hashes()[found]


def restore(copy, name="dense"):
    copy = copy.resolve()
    if any(
        (copy / f).resolve() != copy / f or (copy / f).samefile(ROOT / f) for f in FILES
    ):
        raise ValueError("need an independent scratch source tree")
    at = VERSIONS.index(revision(copy))
    end = VERSIONS.index(name)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(copy.parent)
    while at != end:
        step = 1 if at < end else -1
        patch, checksum = STEPS[min(at, at + step)]
        if sha(patch) != checksum:
            raise ValueError(f"changed patch {patch.name}")
        flags = [] if step > 0 else ["--reverse"]
        subprocess.run(
            ["git", "apply", "--whitespace=error-all", *flags, patch],
            cwd=copy,
            env=env,
            check=True,
        )
        at += step
        if revision(copy) != VERSIONS[at]:
            raise ValueError("wrong solver revision")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("version", choices=VERSIONS)
    args = cli.parse_args()
    restore(args.directory, args.version)
