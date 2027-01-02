"""Use exactly the long control workers. Change just the source of target values."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import run


def cases():
    for spec, _ in run.qa.panel(run.SEEDS):
        if spec["method"] == "dqn":
            yield spec | {"sync": run.STEPS}
            yield spec | {"method": "returns"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("file", type=Path)
    args = cli.parse_args()
    binary = args.program.resolve(strict=True)
    info = run.meta(binary)
    source = run.cfg.binary_id(Path(__file__))
    with args.file.open("xb") as stream:
        stream.write(run.qa.encoded(info | {"collect": source}) + b"\n")
        for spec in cases():
            print(spec["task"], spec["method"], spec["seed"], flush=True)
            stream.write(run.qa.encoded(run.trial(binary, spec)) + b"\n")
            stream.flush()
        run.qa.require(run.meta(binary) == info, "changed sources or device")


if __name__ == "__main__":
    main()
