# usage: python3 -BS tapes.py --records DIR
"""Rebuild every decision on all eight tapes as a separate, slower check."""

import argparse
import lzma
from pathlib import Path

from collect import panels, verify
from replay import cases, choices, policy, require


def audit(records):
    verify("protocol.sha256")
    count = 0
    for split, first, n in panels():
        path = records / f"{split}.tsv.xz"
        with lzma.open(path, "rt", encoding="ascii") as stream:
            for seed in range(first, first + n):
                for case in cases(seed, split in ("a", "b")):
                    fields = stream.readline().rstrip("\n").split("\t")
                    require(fields[:11] == case.prefix, f"header in {split} {seed}")
                    h = int(fields[2])
                    predicted = {}
                    for key, field in zip(choices(), fields[11:], strict=True):
                        name, window, c = key
                        settings = case.menus[name], window, c
                        if settings not in predicted:
                            predicted[settings] = "".join(
                                policy(*settings, case.tapes[i : i + h])
                                for i in range(0, 8 * h, h)
                            )
                        plans = field.rsplit(",", 1)[-1]
                        require(
                            predicted[settings] == plans,
                            f"decisions in {split} {seed} {fields[1]} {h} {key}",
                        )
                        count += len(plans)
            require(not stream.read(1), f"extra records in {split}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(usage="python3 -BS tapes.py --records DIR")
    parser.add_argument("--records", type=Path, required=True)
    print(f"Verified {audit(parser.parse_args().records):,} decisions")
