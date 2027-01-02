"""Build and verify the worker inside a staged tree, including on a remote GPU."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"


def build(work):
    features = (work / "features.txt").read_text().strip()
    cpu = features == "cpu"
    common = ["--manifest-path", "burn/Cargo.toml", "--locked",
              "--no-default-features", "--features", features]
    if cpu:
        command = ["cargo", "build", *common, "--bin", "probe"]
    else:
        command = ["cargo", "test", "--release", *common, "--lib", "--no-run"]
    result = subprocess.run(
        [*command, "--message-format=json"], cwd=work, stdout=subprocess.PIPE
    )
    binaries = []
    optimizers = set()
    for line in result.stdout.splitlines():
        obj = json.loads(line)
        if obj.get("executable"):
            binaries.append(obj["executable"])
        if obj.get("reason") == "compiler-message":
            print(obj["message"]["rendered"], file=sys.stderr)
        if obj.get("target", {}).get("name") == "burn_optim":
            optimizers.add(obj["package_id"])
    result.check_returncode()
    if optimizers != {f"{REGISTRY}#burn-optim@0.22.1"}:
        raise ValueError(f"unexpected optimizer origin: {optimizers}")
    (binary,) = binaries
    worker = work / "worker"
    shutil.copy2(binary, worker)
    if cpu:
        subprocess.run([worker], cwd=work, check=True)
        return
    tests = subprocess.check_output([worker, "--list"], cwd=work, text=True)
    required = (
        "continuation::live_groups_use_real_clocks_and_own_their_published_state",
        "continuation::final_gradient_failure_rolls_back_the_earlier_target_copy",
        "timing::live_timing_lake",
        "timing::live_solo_cliff",
    )
    if not all(f"dqn::rolling::{test}: test" in tests for test in required):
        raise ValueError("missing published-optimizer comparison tests")
    subprocess.run(
        [worker, "dqn::rolling::", "_capture::groups::", "--test-threads=1"],
        cwd=work,
        check=True,
    )


if __name__ == "__main__":
    build(Path(__file__).resolve().parent)
