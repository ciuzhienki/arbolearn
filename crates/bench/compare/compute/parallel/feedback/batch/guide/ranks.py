"""Independently calculate the primary paired order statistics in decimal arithmetic."""
# usage: python3 -BS ranks.py LOCAL REMOTE

import argparse
from collections import defaultdict
from decimal import Decimal, localcontext
from math import comb
from pathlib import Path


def middle(values):
    values = sorted(values)
    n = len(values)
    if not n or n % 2:
        raise ValueError("expected pairs")
    return (values[n // 2] + values[n // 2 - 1]) / 2


def confirm(path):
    records = defaultdict(dict)
    cells = {"short", "menu", "large", "wide", "peak"}
    for row in path.read_text().splitlines():
        i, case, _, _, _, _, _, block, arm, *timers = row.split()
        if case not in cells or block == "0":
            continue
        values = records[int(i), case, int(block)]
        if arm in values or arm not in ("base", "both"):
            raise ValueError("bad pairing")
        values[arm] = int(timers[-1])
    n = len(records) // 20
    if n not in (12, 40) or len(records) != 20 * n:
        raise ValueError("incomplete primary panel")
    statistics = []
    with localcontext() as ctx:
        ctx.prec = 50
        for i in range(n):
            product = Decimal(1)
            for name in sorted(cells):
                clocks = [records[i, name, k] for k in range(1, 5)]
                product *= middle(Decimal(r["both"]) / r["base"] for r in clocks)
            statistics.append(product ** Decimal("0.2"))
        estimate = middle(statistics)
        bound = sorted(statistics)[27] if n == 40 else estimate
        print(n, round(estimate, 12), round(bound, 12), bound < Decimal(".90"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path, nargs="+")
    tail = sum(comb(40, j) for j in range(28, 41))
    print("four upper limits", 4 * tail, 2**40, 4 * tail / 2**40)
    for file in cli.parse_args().records:
        confirm(file)
