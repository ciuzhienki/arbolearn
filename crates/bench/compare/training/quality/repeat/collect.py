"""Repeat all long CliffWalking fits and keep two earlier replay lengths."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run

LENGTHS = (1024, 896, 960)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("file", type=Path)
    args = cli.parse_args()
    binary = args.program.resolve(strict=True)
    info = run.meta(binary)
    source = run.cfg.binary_id(Path(__file__))
    with args.file.open("xb") as stream:
        header = info | {"collect": source, "lengths": LENGTHS}
        stream.write(run.qa.encoded(header) + b"\n")
        for steps in LENGTHS:
            run.STEPS = steps
            for spec, _ in run.qa.panel(run.SEEDS):
                if spec["task"] == "cliff":
                    print(steps, spec["method"], spec["seed"], flush=True)
                    row = run.trial(binary, spec)
                    stream.write(run.qa.encoded(row) + b"\n")
                    stream.flush()
        run.STEPS = info["steps"]
        run.qa.require(run.meta(binary) == info, "changed sources or device")


if __name__ == "__main__":
    main()
