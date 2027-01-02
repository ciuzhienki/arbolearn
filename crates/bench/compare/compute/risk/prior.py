# usage: python3 -BS prior.py --records DIR
"""Trace the previous losses and severe outcomes to evidence at reset."""

import argparse
import csv
import hashlib
import lzma
from collections import defaultdict
from pathlib import Path
from statistics import fmean

FILTERS = (
    Path(__file__).resolve().parents[5]
    / "docs/performance/generalization/transfer-budget/slippery"
    / "adaptive/shift/refit/confirm/tail/escape/filters"
)


def panels(directory, gap):
    sub = "gap" if gap else "."
    for digest in (FILTERS / sub / "records.sha256").read_text().splitlines():
        checksum, name = digest.split()
        path = directory / sub / name
        with path.open("rb") as raw:
            if hashlib.file_digest(raw, "sha256").hexdigest() != checksum:
                raise ValueError(f"invalid archive {name}")
        with lzma.open(path, "rt", newline="") as raw:
            yield from cases(csv.reader(raw), gap)


def cases(rows, gap):
    """Expand menu aliases and reconstruct the switch from the two masks."""
    laws = (
        (0.88, 0.86, 0.85, 0.84, 0.83, 0.82, 0.8)
        if gap
        else (1, 0.99, 0.97, 0.95, 0.9, 0.7, 1 / 3)
    )
    for row in rows:
        if row[:2] != ["escape", "pilot"]:
            raise ValueError("expected calibration")
        h, law, errors = map(int, row[2:5])
        menus = []
        for menu in range(3):
            item = next(rows)
            if item[:3] == ["escape", "same", str(menu)]:
                group = menus[int(item[3])]
            else:
                if item[:3] != ["escape", "menu", str(menu)]:
                    raise ValueError("missing menu")
                group = []
                for _ in range(24):
                    guard = next(rows)
                    if guard[:2] != ["escape", "guard"]:
                        raise ValueError("missing local policy")
                    clean = int(guard[41][-1], 16) & ~int(guard[42][-1], 16)
                    action = int(guard[43][-1])
                    bit = 1 << action
                    fell = bool(bit & int(guard[42][-1], 16))
                    can_exit = bit & int(guard[41][-1], 16)
                    switch = action < 4 and not can_exit and clean.bit_count() == 1
                    moved = next(rows) if switch else guard
                    if switch and (
                        moved[:2] != ["escape", "move"]
                        or moved[2][:-1] != guard[43][:-1]
                        or (1 << int(moved[2][-1])) != clean
                    ):
                        raise ValueError("change outside the predicted reset action")
                    use = (6 * errors >= 1184) if gap else fell
                    selected = moved if use else guard
                    effect = float(selected[-6]) - float(guard[-6])
                    loss = effect < -1e-8
                    severe = (
                        law >= 5 and guard[3] == "96" and float(selected[-3]) < -1000
                    )
                    if loss if gap else severe:
                        key = (
                            "variation" if gap else "fall",
                            f"{laws[law]:.4f}",
                            guard[3],
                            f"{action}>{selected[-7][-1]}",
                            int(fell),
                            clean.bit_count(),
                        )
                        group.append(
                            (
                                key,
                                h,
                                int(guard[2]),
                                effect,
                                float(selected[-1]) - float(guard[-1]),
                                float(selected[-3]),
                                float(moved[-3]),
                            )
                        )
            menus.append(group)
            yield from group


def report(directory):
    groups = defaultdict(list)
    for gap in (True, False):
        for key, *row in panels(directory, gap):
            groups[key].append(row)
    print(
        "rule\tlaw\tcap\taction\toriginal_fell\tclean_exits\tcases\thistories\tpairs"
        "\tmean_change\tworst_change\tfall_change\treset_return\tescape_reset"
    )
    for key, rows in sorted(groups.items()):
        h, _, effect, risk, score, escape = zip(*rows, strict=True)
        print(
            *key,
            len(rows),
            len(set(h)),
            len({(r[0], r[1]) for r in rows}),
            *(
                f"{v:.8f}"
                for v in (
                    fmean(effect),
                    min(effect),
                    fmean(risk),
                    fmean(score),
                    fmean(escape),
                )
            ),
            sep="\t",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    report(parser.parse_args().records)
