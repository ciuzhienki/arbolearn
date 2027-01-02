"""Verify patch sets in temporary sources. Only explicit build or test modes run Cargo."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pool
from prepare import CARGO, WORKER, apply, copy_source, source_hashes
from study import digest

ARCHIVE = "c8494d0b834cd9319ea0b0a6c756f7b163ad94a096d964cb91b9d1e0757b3295"
CPU_LOCK = "78b39e849cc0824e3f8157cd112c0bd3f70aab6b7f8a2340f8d27902fe706052"
ENV = {
    "CARGO_INCREMENTAL": "0",
    "CUDARC_CUDA_VERSION": "13000",
    "MCTS_TEST_CUDA": "1",
    "RAYON_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def upstream(directory, archive, *patches):
    directory.mkdir()
    subprocess.run(
        ["tar", "-xf", archive, "--strip-components=1"], cwd=directory, check=True
    )
    if digest(directory / "Cargo.lock") != CPU_LOCK:
        raise ValueError("wrong cubecl-server dependency lock")
    for patch in patches:
        if patch:
            subprocess.run(
                [
                    "patch",
                    "--batch",
                    "--forward",
                    "--fuzz=0",
                    "-p1",
                    "-i",
                    pool.HERE / (patch + ".patch"),
                ],
                cwd=directory,
                check=True,
            )


def cpu(work, archive, out):
    for name, patch in pool.CPU.items():
        path = work / name
        upstream(path, archive, patch, "guard-semantics", "guard-probe")
        if not out:
            continue
        cmd = [
            "cargo",
            "test",
            "--locked",
            "--no-default-features",
            "--features",
            "std,storage-bytes",
            "--lib",
        ]
        env = os.environ | {"CARGO_TARGET_DIR": str(path / "target")}
        with (out / (name + "-threshold.log")).open("x") as log:
            data = {"cwd": path, "stdout": log, "stderr": subprocess.STDOUT}
            subprocess.run(
                [
                    *cmd,
                    "adaptive::tests::guarded_pages::",
                    "--",
                    "--test-threads=1",
                    "--nocapture",
                ],
                **data,
                env=env | {"CUBECL_TRACE_GUARDS": "1"},
                check=True,
            )
            rc = subprocess.run(
                [*cmd, "--", "--test-threads=1"], **data, env=env, check=False
            ).returncode
        if rc != (101 if name == "control" else 0):
            raise RuntimeError(f"unexpected {name} library status {rc}")
        if name == "control":
            # Repeat only after preserving the failure with the original test constant.
            source = path / "src/memory_management/memory_manage.rs"
            old = "const METADATA_PAGE: u64 = 8 * MIB;"
            text = source.read_text()
            if text.count(old) != 1:
                raise ValueError("unexpected metadata-page expectation")
            source.write_text(text.replace(old, old.replace("8 *", "2 *")))
            with (out / "control-accounting.log").open("x") as log:
                subprocess.run(
                    [*cmd, "--", "--test-threads=1"],
                    cwd=path,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    if out:
        pool.publish(pool.burst(out), False, pool.DOCS)


def patch_lock(path):
    # Cargo represents a local path by dropping the source and checksum only.
    lock = path / "Cargo.lock"
    header = rb'(\[\[package\]\]\nname = "cubecl-server"\nversion = "0\.11\.4"\n)'
    source = (
        b'source = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "'
        + ARCHIVE.encode()
        + b'"\n'
    )
    data, count = re.subn(header + re.escape(source), rb"\1", lock.read_bytes())
    if count != 1:
        raise ValueError("expected the published cubecl-server 0.11.4")
    lock.write_bytes(data)
    with (path / "Cargo.toml").open("a") as manifest:
        manifest.write('\n[patch.crates-io]\ncubecl-server = { path = "server" }\n')
    return digest(lock)


def gpu(work, archive, out):
    copy_source(work)
    source_hashes(work, "baseline")
    original = (work / WORKER).read_bytes()
    env = os.environ | ENV | {"CARGO_TARGET_DIR": str(work / "build")}
    binaries, sources, package = [], [], []
    for key in pool.ARMS:
        path = work / "burn"
        if key == "baseline":
            apply(work, "score")
        elif key == "score":
            (work / WORKER).write_bytes(original)
            package.append(f"{digest(work / WORKER)}  {WORKER}\n")
        else:
            path = work / ("test-" + key)
            shutil.copytree(work / "burn", path)
            upstream(path / "server", archive, key)
            record = (
                f"{digest(pool.HERE / (key + '.patch'))}  pool-review/{key}.patch\n"
            )
            package.append(record)
            sources.extend([record, f"{patch_lock(path)}  {path.name}/Cargo.lock\n"])
        if not out:
            continue
        (path / "src/lib.rs").touch()
        (path / "bench/q_control.rs").touch()
        cmd = [
            str(path / "Cargo.toml") if arg == "burn/Cargo.toml" else arg
            for arg in CARGO
        ]
        subprocess.run(
            ["cargo", "build", *cmd, "--example", "q_control"],
            cwd=work,
            env=env,
            check=True,
        )
        binary = out / ("q-" + key)
        shutil.copy(work / "build/release/examples/q_control", binary)
        binaries.append(f"{digest(binary)}  {binary.name}\n")
    if out:
        for filename, rows in (
            ("pool", package),
            ("sources", sources),
            ("binaries", binaries),
        ):
            (out / (filename + ".sha256")).write_text("".join(rows))
        pool.certificates(out)


def snapshots(out):
    pool.certificates(out)
    for arm in pool.ARMS:
        name = "q-" + arm
        if not (out / name).is_file():
            raise FileNotFoundError(out / name)
    for i, (case, changes) in enumerate(pool.CASES.items()):
        dest = out / case
        dest.mkdir()
        spec = json.dumps(
            {"engine": "graph", "inference": "graph", "steps": 35} | changes
        )
        for arm in pool.ARMS if i % 2 == 0 else reversed(pool.ARMS):
            env = os.environ | ENV
            if arm == "guard-probe":
                env["CUBECL_TRACE_GUARDS"] = "1"
            with (
                (dest / (arm + ".json")).open("xb") as data,
                (dest / (arm + ".err")).open("xb") as err,
            ):
                subprocess.run(
                    [out / ("q-" + arm), "--memory", spec],
                    stdout=data,
                    stderr=err,
                    env=env,
                    timeout=90,
                    check=True,
                )
    rows = pool.tables(out)["memory.csv"]
    if any(r["max_abs_online"] or r["max_abs_target"] for r in rows):
        raise ValueError("allocator-only change affected model weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crate", type=Path, help="cached cubecl-server-0.11.4.crate")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--cpu", type=Path, help="run the CPU tests into a new directory"
    )
    modes.add_argument(
        "--build",
        type=Path,
        help="build release q_control binaries into a new directory",
    )
    modes.add_argument(
        "--memory",
        type=Path,
        help="launch 55 GPU snapshot processes using a prior --build output",
    )
    args = parser.parse_args()
    for key in ("CUDA_LAUNCH_BLOCKING", "CUBECL_TRACE_GUARDS", "JAX_DISABLE_JIT"):
        os.environ.pop(key, None)
    if args.memory:
        return snapshots(args.memory.resolve())
    archive = args.crate
    if not archive:
        home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
        archive = next(
            (home / "registry/cache").glob("*/cubecl-server-0.11.4.crate"), None
        )
    if not archive or digest(archive) != ARCHIVE:
        parser.error("provide --crate with the published cubecl-server 0.11.4 archive")
    out = args.cpu or args.build
    if out:
        out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="pool-") as work:
        if not args.build:
            cpu(Path(work), archive.resolve(), args.cpu)
        if not args.cpu:
            gpu(Path(work), archive.resolve(), args.build)


if __name__ == "__main__":
    main()
