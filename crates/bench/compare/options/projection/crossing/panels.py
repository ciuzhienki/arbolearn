"""Run the four frozen crossing panels and store each four-block slice once."""

import argparse
import subprocess
from hashlib import sha256
from pathlib import Path

SUITE = "observed::projection::crossing::"
PANELS = {"first": range(2201, 2217), "second": range(2301, 2317)}
ARMS = {"views": "upgwln", "review": "plsrf"}


def save(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"replay differs in {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def run(binary, name):
    command = [str(binary.resolve()), SUITE + name, "--test-threads=1"]
    if name:
        command += ["--ignored", "--exact", "--nocapture"]
    result = subprocess.run(command, stdout=subprocess.PIPE, check=True)
    if b"test result: ok. 1 passed" not in result.stdout:
        raise ValueError(f"expected one test for {name}")
    return result.stdout.splitlines(keepends=True)


def collect(binary, root):
    run(binary, "")
    for panel, blocks in PANELS.items():
        for study, arms in ARMS.items():
            name = f"{study}_{panel}"
            raw = run(binary, name)
            (header,) = [line for line in raw if line.startswith(b"task,block,")]
            rows = [line for line in raw if line.startswith((b"stop-", b"fail-"))]
            if len(rows) != len(blocks) * 14 * len(arms):
                raise ValueError(f"incomplete {name}")
            for first in blocks[::4]:
                group = range(first, first + 4)
                data = [r for r in rows if int(r.split(b",", 2)[1]) in group]
                if len(data) != 4 * 14 * len(arms):
                    raise ValueError(f"missing blocks starting at {first}")
                path = root / study / f"{first}-{first + 3}.csv"
                save(path, header + b"".join(data))
            print(
                name, len(rows), sha256(header + b"".join(rows)).hexdigest(), flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    collect(args.binary, args.archive)
