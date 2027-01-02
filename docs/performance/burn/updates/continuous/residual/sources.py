"""Check the Othello student sources against the files sent to the T4."""

import argparse
from hashlib import sha256
from pathlib import Path

BURN = {
    "matched80": "e2e427c19c56d8017762f9a990a8de2d9de768a9d641cd1e67e9ba4d68febfe1",
    "shared84": "c73b19b07275e1f22405e082a65d595a628a60a5c7ca924936fd47d6ff5af5c6",
    "heads91": "bfff9e91715ed2090dcc3c507c17a0f94ac8a3157c6ef20ce5dbc5d929fe3169",
}
LEGACY_JAX = "cd39f940daaa0e93358da71e8e59df338ccad9ffb8188cf74f6a4b995ccc2f4b"
HEADS_JAX = "4d3225b89df8c14b27f661d32294e976b1a836cfa31a7d7bd4ba2d944ae3ea47"
JAX_FILES = {
    f"bench/compare/python/othello_fit/{name}.py"
    for name in ("__init__", "student", "worker")
}
TREES = ("burn/src", "burn/bench", "burn/examples/othello", "bench/compare/src/othello")


def burn_files(root, label):
    names = {"burn/Cargo.toml", "burn/examples/othello.rs"}
    for tree in TREES:
        for path in (root / tree).rglob("*"):
            if path.suffix in {".rs", ".cu", ".h"}:
                names.add(path.relative_to(root).as_posix())
    # Reversing the patches removes declarations but leaves unused files.
    if label != "heads91":
        names -= {"burn/src/_network/heads.rs", "burn/src/_residual/tests/heads.rs"}
    if label == "matched80":
        names.discard("burn/src/_network/rectifier.rs")
    return names


def fingerprint(root, names):
    digest = sha256()
    for name in sorted(names):
        path = root / name
        if path != path.resolve(strict=True):
            raise ValueError(f"symbolic link in source path {name}")
        checksum = sha256(path.read_bytes()).hexdigest()
        digest.update(f"{checksum}  {name}\n".encode())
    return digest.hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label", choices=BURN)
    cli.add_argument("root", nargs="?", type=Path, default=Path())
    args = cli.parse_args()
    root = args.root.resolve(strict=True)
    expected_jax = HEADS_JAX if args.label == "heads91" else LEGACY_JAX
    for worker, names, expected in (
        ("Burn", burn_files(root, args.label), BURN[args.label]),
        ("JAX", JAX_FILES, expected_jax),
    ):
        actual = fingerprint(root, names)
        print(args.label, worker, len(names), actual)
        if actual != expected:
            raise SystemExit(f"{worker} sources differ from the recorded files")
