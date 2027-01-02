"""Check the same visit-index inputs under the ordinary release profile."""

import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import audit
from report import tsv
from scope import (
    CPUS,
    HERE,
    ROOT,
    check,
    inventory,
    open_keys,
    prior,
    schedule,
    sha,
    sources,
)
from trial import PHASES, command, read


def compile_pair(work):
    previous = prior(work).parents[1]
    current = work / "current"
    for source in inventory(HERE / "library.sha256"):
        (current / source).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, current / source)
    # Use the package's default features, leaving out examples and development dependencies.
    package = (ROOT / "Cargo.toml").read_text().split("[dev-dependencies]", 1)[0]
    manifest = package + "[workspace]\n"
    links = []
    receipts = {}
    for folder, name in [(previous, "original"), (current, "arbolearn")]:
        (folder / "Cargo.toml").write_text(manifest)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("CARGO_PROFILE_", "CARGO_TARGET_"))
            and k not in ("RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")
        }
        env["CARGO_ENCODED_RUSTFLAGS"] = (
            "-Cmetadata=prior" if name == "original" else ""
        )
        subprocess.run(
            [
                "cargo",
                "build",
                "--offline",
                "--release",
                "--lib",
                "--jobs",
                "2",
                "--target-dir",
                folder / "target",
            ],
            env=env,
            cwd=folder,
            check=True,
        )
        lib = folder / "target/release/libarbolearn.rlib"
        receipts[name] = sha(lib)
        links.extend(["--extern", f"{name}={lib}"])
    binary = work / "pair"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            *links,
            HERE / "index/pair.rs",
            "-o",
            binary,
        ],
        check=True,
    )
    receipts["tester"] = sha(binary)
    return binary, receipts


def collect(records):
    check(
        platform.machine() == CPUS[0] and len(os.sched_getaffinity(0)) == 1,
        "use one x86-64 CPU",
    )
    with TemporaryDirectory(prefix="arbolearn-profile-") as tmp:
        executable, receipts = compile_pair(Path(tmp))
        portable = command(executable, "--portable")
        audit.portable(portable)
        indices, _ = schedule(open_keys())
        lines = (
            command(executable, *(item[2] for item in indices))
            .decode("ascii")
            .splitlines()
        )
        row = {
            "sources": sources(),
            "code": sha(Path(__file__)),
            "cargo": command("cargo", "--version").decode().strip(),
            "rustc": command("rustc", "--version").decode().strip(),
            "inputs": sha(ROOT / "Cargo.toml"),
            "binaries": receipts,
            "portable": portable.decode("ascii")
            == (records / "portable.out").read_text("ascii"),
            "lines": lines,
        }
        return row


def verify(records, row):
    receipt = sources()
    check(
        row["code"] == sha(Path(__file__)) and row["sources"] == receipt,
        "wrong release source",
    )
    check(row["inputs"] == sha(ROOT / "Cargo.toml"), "wrong package")
    check(row["portable"] is True, "different exact draws")
    data = (records / "portable.out").read_bytes()
    reference = []
    for phase in PHASES:
        _, lines, _ = read(records, phase, CPUS[0], receipt, data)
        reference.extend(lines)
    check(
        audit.stable_index(row["lines"]) == audit.stable_index(reference),
        "wrong replay",
    )
    jobs, _ = schedule(open_keys())
    pairs = audit.index(jobs, row["lines"])
    summary = []
    for group in ("validation", "a", "b"):
        for case in audit.SIZES:
            times = [
                pair
                for (panel, _, name), pair in pairs.items()
                if panel == group and case == name
            ]
            ratios = [b / a for a, b in times]
            summary.append(
                [
                    group,
                    case,
                    len(times),
                    median(ratios),
                    min(ratios),
                    max(ratios),
                    sum(b for _, b in times) / sum(a for a, _ in times),
                ]
            )
    return tsv("panel case blocks median best worst pooled", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "release.tsv")
    args = parser.parse_args()
    path = args.records / "release.json"
    if args.record:
        check(
            not path.exists() and not args.output.exists(),
            "release results already exist",
        )
        row = collect(args.records)
        summary = verify(args.records, row)
        with path.open("x") as f:
            f.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        with args.output.open("x") as f:
            f.write(summary)
    else:
        summary = verify(args.records, json.loads(path.read_text()))
        check(args.output.read_text() == summary, "wrong build comparison")
    print("Verified the release comparison for both test panels and validation")


if __name__ == "__main__":
    main()
