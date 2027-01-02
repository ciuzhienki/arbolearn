"""Link in a private copy using the release artifacts recorded for sessions."""

import argparse
import shutil
import subprocess
from pathlib import Path

import schedule as s
from schedule import d

# isort: split
import link


def stage(work):
    main = link.stage(work)
    link.replace(main, "CudaResidual::sessions()", "CudaResidual::tailbatch()")
    path = main.parent / "_residual/cuda/cache/hostgraph/worker"
    path.mkdir()
    shutil.copyfile(s.HERE / "worker.rs", path.with_suffix(".rs"))
    for part in (*s.RULES, s.HERE / "tree.rs"):
        shutil.copyfile(part, path / part.name)
    return main


def build(work, log, check, fresh):
    work.mkdir(parents=True)
    s.sessions.identity()
    saved = d.load(s.sessions.HERE / "worker.json")
    args, libs = link.dependencies(log)
    if not fresh:
        d.check(libs == saved["rlibs"], "expected the same locked release artifacts")
    main = stage(work)
    inputs = [p for p in main.parent.rglob("*") if p.is_file()]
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
    d.check(source == d.digest(d.listing(inputs, main.parent)), "changed source")
    d.save(
        work / "build.json",
        {
            "rustc": subprocess.check_output(
                ["rustc", "--version"], cwd=d.ROOT, text=True
            ).strip(),
            "features": link.FEATURES,
            "library": saved["library"],
            "modules": source,
            "rlibs": libs,
            "binary": d.sha(binary),
            "worker": d.sha(s.HERE / "worker.rs"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--release-log", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    cli.add_argument(
        "--fresh",
        action="store_true",
        help="allow new rlib hashes for a separate reproduction",
    )
    opts = cli.parse_args()
    build(opts.work.resolve(), opts.release_log.resolve(), opts.check, opts.fresh)
