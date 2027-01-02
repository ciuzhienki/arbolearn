"""Optional GMP rational backend for the large arithmetic audit only."""
# usage: python3 -B accelerate.py audit DATA

import argparse
from pathlib import Path

import gmpy2

import cuts
import estimate
import terminal
from input import write

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("pilot", "audit"))
    cli.add_argument("folder", type=Path)
    opt = cli.parse_args()
    print(gmpy2.version(), gmpy2.mp_version(), flush=True)
    # Use standard Python fractions for the same exact recurrences in ordinary tests.
    cuts.F = estimate.F = terminal.F = gmpy2.mpq
    write(opt.stage, opt.folder)
