"""Validate all numerical outputs without regenerating the rational references."""
# usage: python3 -BS precision.py pilot|audit DIRECTORY HOST ARM

import argparse
import hashlib
import math
import struct
from pathlib import Path

from input import key, records
from oracle import require


def read(source, n):
    return struct.unpack(f"<{n}d", source.read(8 * n))


def verify(stage, folder, host, arm):
    material = key(folder.parent, stage)
    worst = [0.0] * 6
    extra = entries = checks = zeros = 0
    with (
        (folder / "answers").open("rb") as answers,
        (folder / "jobs").open() as jobs,
        host.open("rb") as left,
        arm.open("rb") as right,
    ):
        for index, (name, (k, total, lo, hi, rows)) in enumerate(
            records(stage, material)
        ):
            n = len(rows)
            request = [n, k, total, lo, hi, *(z for row in rows for z in row)]
            require(list(map(int, next(jobs).split())) == request, "input stream")
            truth = read(answers, n)
            if name == "large":
                require(all(map(math.isnan, truth)), "unavailable exact result")
                extra += 1
            else:
                require(all(map(math.isfinite, truth)), "missing exact result")
                entries += n
                checks += 1
            machine = []
            for source in (left, right):
                *actual, reverse, closure = read(source, n + 2)
                machine.append(actual)
                require(
                    all(map(math.isfinite, [*actual, reverse, closure])),
                    (index, "finite"),
                )
                if name != "large":
                    err = [abs(x - y) for x, y in zip(truth, actual, strict=True)]
                    worst[0] = max(worst[0], max(err))
                    worst[1] = max(worst[1], math.fsum(err))
                worst[2] = max(worst[2], reverse)
                worst[3] = max(worst[3], closure)
                worst[4] = max(worst[4], abs(math.fsum(actual)))
            if all(m * rows[0][2] == x * rows[0][1] for _, m, x in rows):
                require(not any(v for vec in machine for v in vec), "agreement")
                zeros += 1
            worst[5] = max(
                worst[5], max(abs(x - y) for x, y in zip(*machine, strict=True))
            )
        require(
            not any(source.read(1) for source in (jobs, answers, left, right)),
            "extra rows",
        )
    print("exact", checks, "entries", entries, "larger", extra, "equal", zeros)
    for file in host, arm:
        print(
            "bytes", file.stat().st_size, hashlib.sha256(file.read_bytes()).hexdigest()
        )
    print("entry, total, reversal, closure, sum, machines", *worst)
    for x, limit in zip(worst, (1e-10, 1e-9, 1e-10, 1e-10, 1e-9, 1e-10), strict=True):
        require(x <= limit, "precision gate")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("pilot", "audit"))
    for name in ("folder", "host", "arm"):
        cli.add_argument(name, type=Path)
    opt = cli.parse_args()
    verify(opt.stage, opt.folder, opt.host, opt.arm)
