"""Build a private test executable. Only --check runs synthetic CUDA tests."""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import design as d
import runtime


def stage(work, worker):
    burn = d.ROOT / "crates/burn"
    files = [burn / "Cargo.lock", burn / "Cargo.toml", *(burn / "src").rglob("*")]
    files = [p for p in files if p.is_file()]
    d.check(d.digest(d.listing(files)) == worker["burn"], "changed Burn source")
    target = work / "burn"
    target.mkdir()
    for path in files:
        out = target / path.relative_to(burn)
        out.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, out)
    manifest = target / "Cargo.toml"
    original = manifest.read_text()
    # No example targets are built. Keep path dependencies in the original tree.
    trimmed = (
        original[: original.index("[[example]]")]
        + original[original.index("[dev-dependencies]") :]
    )

    def rewrite(match):
        path = os.path.relpath((burn / match[1]).resolve(), target)
        return "path = " + json.dumps(path)

    manifest.write_text(re.sub(r'path = "(\.\.[^"]*)"', rewrite, trimmed))
    hook = target / "src/_residual/cuda/cache.rs"
    hook.write_text(
        hook.read_text().replace(
            "mod activation;", "mod activation;\n#[cfg(test)]\nmod hostgraph;"
        )
    )
    d.check(d.sha(hook) == worker["cache"], "hook fingerprint")
    for name, expected in worker["modules"].items():
        folder = hook.with_suffix("")
        if name != "hostgraph.rs":
            folder = folder / "hostgraph"
            folder.mkdir(exist_ok=True)
        out = folder / name
        d.write(out, (d.HERE / name).read_bytes())
        d.check(d.sha(out) == expected, "changed module")
    return manifest


def build(work, run_tests):
    signature, worker = d.identity()
    work.mkdir(parents=True)
    manifest = stage(work, worker)
    env = os.environ.copy()
    flags = {
        name
        for name in env
        if env[name]
        and (
            name.endswith("RUSTFLAGS")
            or name in {"RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"}
        )
    }
    d.check(not flags, "unset custom Rust flags or wrappers")
    data = Path(env.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    bundle = data / "tracel" / ("tracel-llvm-" + worker["llvm"])
    llvm = Path(env.setdefault("LLVM_SYS_231_PREFIX", str(bundle)))
    d.check(
        (bundle / ".tracel-llvm-installed").is_file() and llvm.samefile(bundle),
        "missing matching offline LLVM bundle",
    )
    env.update(
        CARGO_INCREMENTAL="0",
        CARGO_PROFILE_RELEASE_DEBUG="0",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS=str(worker["codegen_units"]),
        CUDARC_CUDA_VERSION=worker["cuda_binding"],
        TRACEL_LLVM_BUNDLER_SKIP_CHECKSUM_DOWNLOAD="1",
    )
    env.setdefault("CARGO_TARGET_DIR", str(work / "target"))
    args = [
        "cargo",
        "test",
        "--no-run",
        "--manifest-path",
        manifest,
        "--release",
        "--locked",
        "--offline",
        "-j2",
        "--features",
        worker["cargo_features"],
        "--lib",
        "--message-format=json-render-diagnostics",
    ]
    messages = subprocess.check_output(args, cwd=d.ROOT, env=env)
    rows = list(map(json.loads, messages.splitlines()))
    (exe,) = [
        Path(r["executable"])
        for r in rows
        if r.get("executable") and r["target"]["name"] == "arbolearn_burn"
    ]
    copy = work / "host-test"
    shutil.copy(exe, copy)
    if run_tests:
        runtime.exclusive(runtime.idle())
        log = subprocess.check_output(
            [copy, d.CHECKS, "--test-threads=1", "--nocapture"],
            env=runtime.environment(),
            timeout=runtime.TIMEOUT,
        )
        d.check(
            b"test result: ok. 2 passed; 0 failed;" in log, "missing synthetic checks"
        )
        d.write(work / "checks.log", log)
    d.check(d.identity()[0] == signature, "sources changed during build")
    d.save(
        work / "build.json",
        {
            "binary": d.sha(copy),
            "source": signature,
            "rustc": subprocess.check_output(
                ["rustc", "--version"], cwd=d.ROOT, env=env, text=True
            ).strip(),
            "checked": run_tests,
            "rustflags": {},
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    build(options.work.resolve(), options.check)
