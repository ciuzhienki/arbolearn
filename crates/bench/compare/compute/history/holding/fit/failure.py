"""Locate the largest short-run loss to F+ after the screen. No candidate changes."""

import argparse
import gzip
import struct
from pathlib import Path

from bank import (
    HERE,
    LIVE,
    case,
    choose,
    direct,
    manifest,
    pack,
    require,
    seeds,
    step,
    value,
)
from review import FILES, locked


def diagnose(records):
    locked()
    require(
        manifest(records, FILES) == (HERE / "records.sha256").read_text(),
        "archive digests",
    )
    banks = [case(i, key) for i, key in enumerate(seeds())]
    results = {}
    with gzip.open(records / "fit.txt.gz", "rt", encoding="ascii") as raw:
        for line in raw:
            head, *parts = line.split()
            if head == "T":
                i, n, _ = map(int, parts)
                continue
            arm, rate, count, read = parts[:4]
            t = int(count)
            if (arm, rate, read) == ("G", "2", "L"):
                role = "G"
            elif n == 8 and (arm, rate, read) == ("I", "2", "U") and t in (288, 1152):
                role, t = "F+", t * 2 // 3
            elif n == 64 and (arm, rate, read) == ("D", "1", "L") and t in (144, 576):
                role, t = "F+", t * 4 // 3
            else:
                continue
            q = struct.unpack(">44d", bytes.fromhex(parts[-1]))
            pi = choose(banks[i].order, q)
            require(pack(pi) == int(parts[-2]), "action identity")
            results[n, i, t, role] = pi, q

    def pair(n, i, t):
        return tuple(results[n, i, t, role][0] for role in ("G", "F+"))

    def loss(i):
        g, f = pair(8, i, 192)
        return value(f) - value(g)

    require(len(results) == 64, "readouts")
    same = sum(
        g == f for i in range(8) for t in (192, 768) for g, f in [pair(64, i, t)]
    )
    print("Identical full policies at 64 outcomes", same, "of 16")
    i = max(range(8), key=loss)
    g, f = pair(8, i, 192)
    print("Largest early loss at 8 outcomes on history", i)
    print("Return for G, F+", float(value(g)), float(value(f)))
    print("G matches empirical planning", g == direct(banks[i], 8))
    for s, (a, b) in enumerate(zip(g, f, strict=True)):
        if a == b:
            continue
        print("Disagreement at square", LIVE[s], "actions", a, b)
        print(
            "Branches leading into holes",
            sum(step(LIVE[s], (a + d) % 4) == 11 for d in (-1, 0, 1)),
            "of 3 branches",
        )
        print(
            "Recorded falls for this action",
            banks[i].bank[4 * s + a][:8].count(11),
            "of 8",
        )
        for role in ("G", "F+"):
            q = results[8, i, 192, role][1]
            print(role, "action score difference", q[4 * s + a] - q[4 * s + b])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    diagnose(parser.parse_args().records)
