"""Check native parity and collect the changed allocations from the same maps."""

import argparse
import hashlib
import lzma
import subprocess
from pathlib import Path

from collect import PANELS, generate, inputs

ARMS = ("zero", "half", "raw", "two", "four", "covered")


def searches(name, salt, worker):
    rows = [
        line.removesuffix("raw\n") + arm + "\n"
        for line in inputs(name, salt)
        for arm in ARMS
    ]
    output = subprocess.run(
        [worker.resolve()],
        input="".join(rows).encode("ascii"),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    parsed = output.splitlines(keepends=True)
    if len(parsed) != len(rows):
        raise ValueError("missing fresh tree")
    baseline = b"".join(parsed[2 :: len(ARMS)])
    return baseline, output


def save(path, content):
    with path.open("xb") as out:
        out.write(lzma.compress(content, preset=2))
    print(path.name, len(content), hashlib.sha256(content).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("salt", type=bytes.fromhex)
    parser.add_argument("work", type=Path)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    if len(args.salt) != 32:
        parser.error("expected a 32-byte salt")
    args.records.mkdir(exist_ok=True)
    name = args.panel
    original = generate(name, args.salt, args.work / "native/worker")
    control, data = searches(name, args.salt, args.work / "variant/worker")
    if original != control:
        raise ValueError("one vote failed the native parity check")
    save(args.records / f"{name}.tsv.xz", original)
    save(args.records / f"{name}-fresh.tsv.xz", data)


if __name__ == "__main__":
    main()
