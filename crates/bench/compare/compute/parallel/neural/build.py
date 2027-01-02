"""Use the offline waves build for the neural experiment.

See ../waves/build.py for the Rust, LLVM, CUDA and optional Zig prerequisites.
The two builders can share CARGO_TARGET_DIR. Use separate output directories.
"""

import argparse
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(work, program, cuda, glibc, avx2):
    spec = importlib.util.spec_from_file_location(
        "waves_build", HERE.parent / "waves/build.py"
    )
    waves = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(waves)
    waves.HERE = HERE
    if avx2:
        # Only the CPU comparison in this binary uses these optional features.
        # Do not invalidate the existing dependency build or require them on ARM.
        dependencies = waves.libraries

        def with_fma(env, host, gpu):
            if not host.startswith("x86_64-"):
                raise ValueError("AVX2 requires an x86-64 host")
            return [*dependencies(env, host, gpu), "-Ctarget-feature=+avx2,+fma"]

        waves.libraries = with_fma
    waves.build(work, program, cuda, glibc)


if __name__ == "__main__":
    os.environ.update(MISE_OFFLINE="1", MISE_AUTO_INSTALL="false")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--program", choices=["network"], default="network")
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument(
        "--avx2", action="store_true", help="require an x86-64 CPU with AVX2 and FMA"
    )
    cli.add_argument("--glibc", choices=["2.39"])
    args = cli.parse_args()
    try:
        build(args.work, args.program, args.cuda, args.glibc, args.avx2)
    except (OSError, ValueError) as error:
        cli.error(str(error))
