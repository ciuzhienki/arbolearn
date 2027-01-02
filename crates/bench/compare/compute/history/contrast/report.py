"""Rebuild the finite comparison and verify the published summaries offline."""

import argparse
import hashlib
from itertools import product
from math import fsum
from pathlib import Path

import contrast as c
from verify import verify

HERE = Path(__file__).resolve().parent
GRID = tuple(f"{weight}+{ridge}" for weight, ridge in c.GRID)


def average(vectors):
    rows = list(vectors)
    return tuple(fsum(values) / len(rows) for values in zip(*rows, strict=True))


def line(*fields):
    return (
        "\t".join(f"{x:.12f}" if isinstance(x, float) else str(x) for x in fields)
        + "\n"
    )


def best(row):
    return max(GRID, key=lambda name: row[name][0])


def reports():
    metrics = ("utility", "reward", "hit", "mse")
    matrix = [line("prior", "b", "n", "h", "method", "chosen", *metrics)]
    cells, winners = [], []
    for p, b in product(c.PRIORS, c.OFFSETS):
        block = verify(p, b, c.LENGTHS, c.SCALES, c.GRID)
        for n, h in product(c.LENGTHS, c.SCALES):
            values = block[n, h]
            pick = best(values)
            known = values["known"][0]
            limit = values["posterior"][0]
            c.require(known + 1e-10 >= limit >= values[pick][0] - 1e-10, "upper bounds")
            cells.append(values)
            winners.append(values[pick])
            for name, val in values.items():
                matrix.append(line(p, b, n, h, name, int(name == pick), *val))
    means = {name: average(cell[name] for cell in cells) for name in cells[0]}
    fixed = best(means)
    summary = [line("method", "best_fixed", *metrics)]
    for name, avg in means.items():
        summary.append(line(name, int(name == fixed), *avg))
    summary.append(line("envelope", 0, *average(winners)))
    return {"matrix.tsv": "".join(matrix), "summary.tsv": "".join(summary)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate both tables.")
    args = parser.parse_args()
    digest, name = (HERE / "protocol.sha256").read_text().split()
    c.require(name == "protocol.md", "protocol name")
    c.require(
        hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, "protocol"
    )
    for file, data in reports().items():
        if args.write:
            (HERE / file).write_bytes(data.encode())
        c.require((HERE / file).read_bytes() == data.encode(), file)
        print(f"{file} matches ({len(data.splitlines()) - 1} rows).")


if __name__ == "__main__":
    main()
