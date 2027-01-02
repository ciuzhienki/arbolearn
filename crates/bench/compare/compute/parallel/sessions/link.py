"""Link a private session worker against existing locked release artifacts."""

import argparse
import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import plan as p
from plan import d

BURN = d.ROOT / "crates/burn"
FEATURES = (
    "cpu",
    "cpu-fast",
    "cuda",
    "cuda-fast",
    "cuda-interop",
    "default",
    "resident",
    "search",
)


def replace(path, old, new):
    text = path.read_text()
    d.check(text.count(old) == 1, f"unexpected source in {path.name}")
    path.write_text(text.replace(old, new))


def stage(work):
    import build as host

    # The original release sources and host prediction program are checked
    # before changing only the private module declarations and entry point.
    manifest = host.stage(work, d.load(p.HOST / "worker.json"))
    src = manifest.parent / "src"
    path = src / "_residual/cuda/cache"
    replace(path.with_suffix(".rs"), "#[cfg(test)]\nmod hostgraph;", "mod hostgraph;")
    replace(path / "hostgraph.rs", "mod checks;\nmod profile;", "mod worker;")
    shutil.copyfile(p.HERE / "worker.rs", path / "hostgraph/worker.rs")
    main = src / "lib.rs"
    with main.open("a") as f:
        f.write(
            "\nfn main() -> Result<(), Box<dyn std::error::Error>> { CudaResidual::sessions() }\n"
        )
    return main


def dependencies(log):
    names = {
        k.replace("-", "_")
        for k in tomllib.loads((BURN / "Cargo.toml").read_text())["dependencies"]
    }
    names.update(("serde", "serde_json"))
    parents, links, libs = {}, {}, {}
    features = None
    for line in log.read_bytes().splitlines():
        item = json.loads(line)
        if item["reason"] == "build-script-executed":
            links.update(dict.fromkeys(item["linked_paths"]))
        if item["reason"] != "compiler-artifact":
            continue
        name = item["target"]["name"]
        for filename in map(Path, item["filenames"]):
            if filename.suffix in {".rlib", ".so"}:
                parents[filename.parent] = None
            if filename.suffix != ".rlib" or item["profile"]["opt_level"] != "3":
                continue
            if name == "arbolearn_burn":
                features = tuple(sorted(item["features"]))
            if name in names:
                d.check(
                    libs.setdefault(name, filename) == filename and filename.is_file(),
                    f"missing or ambiguous {name}",
                )
    d.check(
        features == FEATURES and libs.keys() == names,
        "need a locked endplay release metadata file",
    )
    flags = [f"-Ldependency={folder}" for folder in parents] + [
        f"-L{path}" for path in links
    ]
    for name in sorted(names):
        flags.extend(("--extern", f"{name}={libs[name]}"))
    for feature in FEATURES:
        flags.extend(("--cfg", f'feature="{feature}"'))
    return flags, {name: d.sha(libs[name]) for name in sorted(libs)}


def build(work, log, check):
    work.mkdir(parents=True)
    _, saved = d.identity()
    compiler = subprocess.check_output(
        ["rustc", "--version"], text=True, cwd=d.ROOT
    ).strip()
    args, libs = dependencies(log)
    main = stage(work)
    inputs = [f for f in main.parent.rglob("*") if f.is_file()]
    source = d.digest(d.listing(inputs, main.parent))
    flags = [
        "--edition=2024",
        "--crate-name=arbolearn_burn",
        "-Copt-level=3",
        "-Ccodegen-units=16",
        "-Cstrip=symbols",
        "-Dwarnings",
        f"--remap-path-prefix={work}=worker",
        f"--remap-path-prefix={d.ROOT}=.",
        f"--remap-path-prefix={Path.home()}=/build",
        *args,
        main,
    ]
    if check:
        subprocess.run(
            ["clippy-driver", *flags, "--emit=metadata", "--out-dir", work],
            cwd=d.ROOT,
            check=True,
        )
    binary = work / "worker"
    subprocess.run(["rustc", *flags, "-o", binary], cwd=d.ROOT, check=True)
    d.check(
        source == d.digest(d.listing(inputs, main.parent)), "source changed during link"
    )
    d.save(
        work / "build.json",
        {
            "rustc": compiler,
            "features": FEATURES,
            "library": saved["library"],
            "modules": source,
            "rlibs": libs,
            "binary": d.sha(binary),
            "worker": d.sha(p.HERE / "worker.rs"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--release-log", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    build(opts.work.resolve(), opts.release_log.resolve(), opts.check)
