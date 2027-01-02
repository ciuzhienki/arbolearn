"""Cross both source orders against a trusted original Tracking pair."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from crossover import build as prior

PAIR = prior.PAIR.copy()
ROOT = prior.ROOT
PATCH = HERE / "prefix.patch"
PATCH_SHA = "a8727295a5ea930e38c448096475c72045003ac4c7fb3e0911540505aac667e9"
PAIR["IMAGES"] = (
    PAIR["IMAGES"][0],
    "7fab9d9ae8bbf9b5d1d3ed8481538b19913ffee44fb67a08bc938e78b45e3150",
)
RESPONSES = {"ab": "paired", "ba": "reverse", "aa": "identical", "bb": "both"}
BIN_FLAGS = ("-Cstrip=symbols", "-Dwarnings")
LIB_FLAGS = ("--crate-type=rlib", '--cfg=feature="vector-tanh"')
CRATES = {"arbolearn_device": "device_control", "device_variant": "arbolearn_device"}


def stage(folder):
    """Apply only the registered changes in an empty workspace."""
    path = PAIR["DEVICE"]
    if PAIR["image"](ROOT) != PAIR["IMAGES"][0] or PAIR["digest"](PATCH) != PATCH_SHA:
        raise ValueError("Restore the original device tree and registered patch")
    shutil.copytree(ROOT / path, folder / path)
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1"],
        input=PATCH.read_bytes(),
        cwd=folder,
        check=True,
        stdout=subprocess.PIPE,
    )
    if PAIR["image"](folder) != PAIR["IMAGES"][1]:
        raise ValueError("Unexpected candidate image")
    PAIR["adapters"](folder)
    worker = folder / "worker.rs"
    text = worker.read_text()
    modes = '"T16" | "T4" | "F16" | "P16" | "U16"'
    setup = '"T4" => config.root = Some($lib::RootPolicy::from_candidates(4)),'
    timing = "clocks(&cell, &base.actions, || first.run_actions().unwrap(), || second.run_actions().unwrap());"
    if any(text.count(anchor) != 1 for anchor in (modes, setup, timing)):
        raise ValueError("Unexpected worker mode dispatch")
    text = text.replace(modes, modes + ' | "T2" | "D16" | "G16"')
    text = text.replace(
        timing,
        timing
        + """
                let after_x = first.run_columns().unwrap();
                let after_y = second.run_columns().unwrap();
                assert_eq!(base.compare(&report!(cell, after_x), &cell.key, roots), hashes);
                assert_eq!(base.compare(&report!(cell, after_y), &cell.key, roots), hashes);""",
    )
    worker.write_text(
        text.replace(
            setup,
            setup
            + """
                    "T2" => config.root = Some($lib::RootPolicy::from_candidates(2)),
                    "D16" => config.reconsider = true,
                    "G16" => config.transform = $lib::Transform::Gumbel,""",
        )
    )
    shutil.copy(HERE / "probe.rs", folder)
    return folder / path


def record(lines, arm, cuda):
    files = PAIR["bindings"](lines)
    for key, name in CRATES.items():
        if (
            Path(files[key]).name != f"lib{name}.rlib"
            or lines.count(f"{key}={files[key]}") != 1
        ):
            raise ValueError("Physical crate order")
    result = PAIR["identity"](lines, cuda, arm == "aa")
    result["images"] = [PAIR["IMAGES"]["ab".index(key)] for key in arm]
    return result


def verified(path, arm, cuda=True):
    lines = path.read_text().splitlines()
    sidecar = json.loads(path.with_suffix(".json").read_bytes())
    if sidecar != record(lines, arm, cuda):
        raise ValueError(f"Changed library pair or argument list for {arm}")
    return lines


def responses(aa, libraries, arm):
    replace = {
        key: libraries[key]
        for key, image in zip(CRATES, arm, strict=True)
        if image == "b"
    }
    return [
        f"{key}={replace[key]}" if (key := arg.partition("=")[0]) in replace else arg
        for arg in aa
    ]


def build(work, original, cuda):
    aa = verified(original, "aa", cuda)
    flags = prior.flags()
    if cuda:
        deps = prior.dependencies(aa)
    else:
        flags.remove('--cfg=feature="cuda"')
        core = PAIR["bindings"](aa)["arbolearn"]
        deps = [f"-Ldependency={Path(core).parent}", "--extern", f"arbolearn={core}"]
    work.mkdir(parents=True)
    toolchain = {
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "common": [
            flag for flag in flags if not flag.startswith("--remap-path-prefix=")
        ],
        "binary": BIN_FLAGS,
        "library": LIB_FLAGS,
    }
    (work / "toolchain.json").write_text(json.dumps(toolchain, indent=2) + "\n")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        env = os.environ | {"TMPDIR": tmp, "RAYON_NUM_THREADS": "1"}
        folder = Path(tmp)
        source = stage(folder)
        libraries = {}
        for key, name in CRATES.items():
            library = work / f"lib{name}.rlib"
            subprocess.run(
                [
                    "rustc",
                    *flags,
                    *LIB_FLAGS,
                    f"--crate-name={name}",
                    f"--remap-path-prefix={source}=/workspace/crates/device/src",
                    *deps,
                    source / "lib.rs",
                    "-o",
                    library,
                ],
                env=env,
                check=True,
            )
            libraries[key] = library
        for arm, name in RESPONSES.items():
            dest = work / arm
            dest.mkdir()
            args = responses(aa, libraries, arm)
            response = dest / f"{name}.rsp"
            response.write_text("\n".join(args) + "\n")
            response.with_suffix(".json").write_text(
                json.dumps(record(args, arm, cuda), indent=2) + "\n"
            )
            for program in ["worker", "probe"] if arm in ("ab", "ba") else ["worker"]:
                subprocess.run(
                    [
                        "rustc",
                        *flags,
                        *BIN_FLAGS,
                        f"--remap-path-prefix={folder}=/worker",
                        *args,
                        folder / f"{program}.rs",
                        "-o",
                        dest / program,
                    ],
                    env=env,
                    check=True,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--identical-rsp", type=Path, required=True)
    cli.add_argument(
        "--cpu", action="store_true", help="Use the host-only original pair for checks"
    )
    options = cli.parse_args()
    build(options.work.resolve(), options.identical_rsp.resolve(), not options.cpu)
