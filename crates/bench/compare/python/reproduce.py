"""Collect the paired study on two hosts in separate output directories.

On ARM run `python3 reproduce.py arm64 output` beside `trials.py`, `wide`, and `arbolearn-compare`. Copy the output directory back. On x86 use the OpenSpiel Python environment to run `python reproduce.py local results --arm-data output`.
"""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import trials

HERE = Path(__file__).resolve().parent


def record(directory, filename, *command, check=None):
    print(f"Collecting {filename}", file=sys.stderr, flush=True)
    result = subprocess.check_output(command)
    data = json.loads(result)
    if check:
        check(filename, data)
    (directory / filename).write_bytes(result)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("arm64", "local"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm-data", type=Path)
    parser.add_argument("--arm-model", default="ARM64", help="public CPU model only")
    parser.add_argument("--x86-model", default="x86-64", help="public CPU model only")
    args = parser.parse_args()
    out = args.output
    python = sys.executable
    if args.stage == "arm64":
        if platform.machine() != "aarch64":
            parser.error("run the ARM stage on aarch64")
        out.mkdir(parents=True)
        arm = record(out, "arm64.json", python, HERE / "trials.py")
        record(
            out,
            "panel-arm64.json",
            "./arbolearn-compare",
            "panel",
            "1600",
            "11",
            str(trials.SEED),
            "3",
        )
        for name, key in (("arbolearn-compare", "binary"), ("wide", "wide_binary")):
            if trials.sha(Path(name)) != arm[key]:
                parser.error(f"{name} changed during ARM collection")
        return
    if not args.arm_data or platform.machine() != "x86_64":
        parser.error("need --arm-data and an x86-64 host")
    replica = args.arm_data / "panel-arm64.json"
    if not replica.is_file():
        parser.error("missing ARM panel")
    # Only the local stage needs the report reader. Validate before copying.
    import report
    import snapshot

    observations = (args.arm_data / "arm64.json").read_bytes()
    arm = json.loads(observations)
    report.timing(arm)
    before = snapshot.inputs(arm)
    out.mkdir(parents=True)
    (out / "arm64.json").write_bytes(observations)
    native = HERE.parent / "target/release"
    record(
        out,
        "x86-64.json",
        python,
        HERE / "trials.py",
        "--bin-dir",
        native,
        "--wide",
        native / "examples/wide",
    )
    for name, script, argument in (
        ("strength.json", "evidence.py", "panel"),
        ("policies.json", "evidence.py", "policies"),
        ("audit.json", "check_oracle.py", out / "strength.json"),
    ):
        record(out, name, python, HERE / script, argument, check=report.check_fields)
    rustc = subprocess.check_output(["rustc", "--version"], text=True).strip()
    info = snapshot.manifest(
        out, replica, [args.arm_model, args.x86_model], rustc, before
    )
    report.check_fields("build.json", info)
    (out / "build.json").write_text(json.dumps(info, indent=2) + "\n")
    record(out, "study.json", python, HERE / "report.py", "--dir", out)


if __name__ == "__main__":
    main()
