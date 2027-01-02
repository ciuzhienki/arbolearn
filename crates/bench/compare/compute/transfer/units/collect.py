"""Generate independent ring maps and run the serial search worker."""

import argparse
import hashlib
import itertools
import lzma
import subprocess
from pathlib import Path

PANELS = {"develop": 128, "validate": 128, "a": 512, "b": 512}
TERRAINS = ("dry", "wet")
BUDGETS = (8, 32)


def map_code(name, index, salt):
    prefix = f"units:v1:{name}:{index}:".encode("ascii")
    return hashlib.sha256(prefix + salt).hexdigest()[:26]


def inputs(name, salt):
    strides = (1, 2) if name in ("develop", "validate") else (1, 3)
    cases = itertools.product(range(PANELS[name]), TERRAINS, strides, BUDGETS)
    for index, terrain, stride, n in cases:
        code = map_code(name, index, salt)
        yield f"{name} {index} {code} {terrain} {stride} {n} std 0 raw\n"


def generate(name, salt, worker):
    payload = "".join(inputs(name, salt)).encode("ascii")
    output = subprocess.run(
        [worker.resolve()], input=payload, stdout=subprocess.PIPE, check=True
    ).stdout
    if output.count(b"\n") != 8 * PANELS[name]:
        raise ValueError("worker returned an incomplete panel")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("salt", type=bytes.fromhex)
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if len(args.salt) != 32:
        parser.error("expected a 32-byte salt")
    data = generate(args.panel, args.salt, args.worker)
    with args.output.open("xb") as out:
        out.write(lzma.compress(data, preset=2))
    print(args.panel, len(data), hashlib.sha256(data).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
