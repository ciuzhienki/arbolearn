"""Check both hosts' output and fingerprint the files present during collection."""

import argparse
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path

import report
import trials

BENCH = report.ROOT / "crates/bench/compare"
KERNELS = ("crates/mdp", "crates/numerics", "crates/sampling")


def source_hash():
    files = [report.ROOT / "Cargo.toml", BENCH / "Cargo.toml", BENCH / "Cargo.lock"]
    for package in KERNELS:
        files.append(report.ROOT / package / "Cargo.toml")
        files.extend((report.ROOT / package / "src").rglob("*.rs"))
    for root in (report.ROOT / "src", BENCH / "src", BENCH / "examples"):
        files.extend(root.rglob("*.rs"))
    files.extend(
        BENCH / "python" / name
        for name in (
            "check_oracle.py",
            "trials.py",
            "evidence.py",
            "validate_sampled.py",
            "sampled_bench.py",
            "common.py",
            "openspiel_bench.py",
        )
    )
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(f"{path.relative_to(report.ROOT)} {trials.sha(path)}\n".encode())
    return digest.hexdigest()


def executables(folder):
    return {
        "binary": trials.sha(folder / "arbolearn-compare"),
        "wide_binary": trials.sha(folder / "examples/wide"),
    }


def check_binaries(name, data, expected):
    for key, digest in expected.items():
        report.require(data[key] == digest, f"{name} {key} mismatch")


def inputs(arm):
    """Detect changes at the two endpoints. These hashes cannot prove build origin."""
    target = BENCH / "target"
    report.require(arm["architecture"] == "aarch64", "unexpected ARM architecture")
    binaries = executables(target / "aarch64-unknown-linux-gnu/release")
    check_binaries("arm64", arm, binaries)
    lock = (BENCH / "Cargo.lock").read_bytes()
    return {
        "arm64": binaries,
        "x86-64": executables(target / "release"),
        "sampled": trials.sha(target / "release/examples/sampled"),
        "source_sha256": source_hash(),
        "lock_sha256": hashlib.sha256(lock).hexdigest(),
        "packages": [
            [p["name"], p["version"]] for p in tomllib.loads(lock.decode())["package"]
        ],
    }


def manifest(directory, replica_path, models, rustc, before=None):
    def read(name):
        return json.loads((directory / name).read_bytes())

    current = inputs(read("arm64.json"))
    if before is not None:
        for key, previous in before.items():
            report.require(current[key] == previous, f"{key} changed during collection")
    check_binaries("x86-64", read("x86-64.json"), current["x86-64"])
    panel, games = read("strength.json"), read("policies.json")
    replica = trials.sha(replica_path)
    report.require(
        replica == report.replica_hash(panel), "different Rust solutions or actions"
    )
    report.require(current["sampled"] == games["binary"], "wrong sampled")
    return {
        "schema": 2,
        "models": models,
        "base": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=report.ROOT, text=True
        ).strip(),
        "dirty": bool(
            subprocess.check_output(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--",
                    "src",
                    "Cargo.toml",
                    *KERNELS,
                    "crates/bench/compare",
                ],
                cwd=report.ROOT,
            )
        ),
        "rustc": rustc,
        "source_sha256": current["source_sha256"],
        "arm_panel_sha256": replica,
        "lock_sha256": current["lock_sha256"],
        "packages": current["packages"],
        "observations_sha256": {
            name: trials.sha(directory / name) for name in report.RAW
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replica", type=Path, help="unmodified ARM panel stdout")
    parser.add_argument("--dir", type=Path, default=report.DATA)
    parser.add_argument("--rustc", required=True, help="output of rustc --version")
    parser.add_argument("--arm-model", default="ARM64", help="public CPU model only")
    parser.add_argument("--x86-model", default="x86-64", help="public CPU model only")
    args = parser.parse_args()
    info = manifest(
        args.dir, args.replica, [args.arm_model, args.x86_model], args.rustc
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
