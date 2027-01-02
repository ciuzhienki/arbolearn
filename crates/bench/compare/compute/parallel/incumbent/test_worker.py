"""Exercise the compiled worker using only deterministic public examples."""

import argparse
import subprocess
from pathlib import Path

from audit import DENSITY, JOINT, LIMITS, PASS, WARM, match, request, require, verify
from start import Plan
from test_start import toy

KEY = b"public checks"


def ordinary(n, width, cap):
    rows = []
    for t in range(n):
        row = [(0, (0, 0))]
        for j in range(width):
            row.append(
                (
                    1 + (t * 19 + 17 * j) % 73,
                    (1 + (7 * t + 5 * j) % 36, 1 + (13 * t + 11 * j) % 29),
                )
            )
        rows.append(tuple(row))
    return Plan(cap, tuple(rows))


def examples():
    return [
        toy([(4, 4), (6, 2), (9, 4)], 4),
        toy([(3, 1), (3, 1)], 1),
        toy([(20, 28), (36, 33), (8, 7), *[(1, 4)] * 15], 39),
        toy([(20, 28), (33, 33), (8, 7), *[(1, 4)] * 15], 39),
        ordinary(18, 1, (137, 171)),
        ordinary(12, 2, (107, 142)),
        ordinary(6, 2, (0, 0)),
        ordinary(6, 1, (720, 720)),
        Plan((40, 40), (((0, (0, 0)), (100, (40, 40)), (100, (40, 40))),) * 18),
    ]


def run(binary):
    times = {i: 10 + 10 * i for i in range(len(LIMITS))}
    times.update({WARM: 32, WARM + 1: 25})
    require(match(times) == (4, 42), "charge preparation")
    times[8] = 40
    require(match(times) == (9, 42), "use last affordable limit")
    times[11] = 35
    require(match(times) == (11, 42), "allow exact solution")
    plans = examples()
    raw = subprocess.check_output([binary], input=request(plans, KEY))
    answers = verify(raw, plans, KEY)
    require(
        (answers[4][0][1][11], answers[4][0][WARM + 1][11]) == (10, 11),
        "interrupted peak",
    )
    require(
        answers[2][0][WARM + 1][4] == 37 and answers[3][0][WARM + 1][4] == 29,
        "tick sensitivity",
    )

    def rejected(corrupt, reason):
        try:
            verify(corrupt, plans, KEY)
        except ValueError as error:
            require(str(error) == reason, "wrong rejection")
        else:
            raise ValueError("invalid transcript")

    rejected(raw.replace(b"0 ", b"1 ", 1), "clock or order")
    rejected(raw + b"0\n", "unexpected data")
    for code, index in (
        (1, 4),
        (WARM, 6),
        (WARM + 1, 7),
        (PASS, 19),
        (DENSITY, 23),
        (JOINT, 25),
    ):
        lines = raw.splitlines()
        n = next(
            i for i, row in enumerate(lines) if row.startswith(f"0 {code} ".encode())
        )
        fields = list(map(int, lines[n].split()))
        fields[index + 3] += 1
        lines[n] = " ".join(map(str, fields)).encode()
        rejected(b"\n".join(lines) + b"\n", f"plan 0, command {code}")
    for prefix in (b"0 19 1", b"0 1 1 2 2 101 1 1", b"0 1 1 2 2 1 41 1"):
        result = subprocess.run(
            [binary], input=prefix + b"\n", capture_output=True, check=False
        )
        require(
            result.returncode != 0 and b"assertion failed" in result.stderr,
            "out of range plan accepted",
        )
    print(
        "Verified all prices, starts, visits, checks, certificates, and timing order on public inputs."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker", type=Path, required=True)
    run(cli.parse_args().worker.resolve(strict=True))
