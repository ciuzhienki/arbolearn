"""Use the same locked dependencies and CPU floating point options as the network study."""

import argparse
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    os.environ.update(MISE_OFFLINE="1", MISE_AUTO_INSTALL="false")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--avx2", action="store_true")
    cli.add_argument("--glibc", choices=["2.39"])
    args = cli.parse_args()
    spec = importlib.util.spec_from_file_location(
        "build_network", HERE.parent / "neural/build.py"
    )
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    support.HERE = HERE
    support.build(args.work, "worker", args.cuda, args.glibc, args.avx2)
