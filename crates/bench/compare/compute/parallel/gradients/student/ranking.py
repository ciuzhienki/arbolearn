"""Certify a strictly increasing residual policy for every exported weight vector."""

import argparse
import gzip
import json
from fractions import Fraction as F
from pathlib import Path

from data import HERE, NAMES, RATES, SEEDS
from positions import checksum, expect
from report import directed, table


def floor(weights):
    if len(weights) != 49:
        raise ValueError("expected a four by eight by one model")
    w = list(map(F, weights))
    slope = F(1)
    for j in range(8):
        left = w[40 + j] * w[j] / 8
        right = left + w[40 + j] * w[j + 8]
        slope += min(0, left, right)
    return slope


def audit(records):
    path = records / "student/models.jsonl.gz"
    expect(
        (HERE / "models.sha256").read_text().strip()
        == checksum(path) + "  models.jsonl.gz",
        "weights",
    )
    rows = {m: [] for m in NAMES}
    with gzip.open(path) as z:
        data = iter(map(json.loads, z))
        next(data)
        for seed in SEEDS:
            expect(next(data)["seed"] == seed, "order")
            for j, m in enumerate(NAMES):
                for rate in RATES:
                    row = next(data)
                    expect(
                        (row["seed"], row["method"], row["rate"]) == (seed, j, rate),
                        "fit",
                    )
                    rows[m].append(floor(row["weights"]))
        expect(next(data, None) is None, "count")
    return table(
        [
            {
                "method": m,
                "fits": len(g),
                "positive": sum(x > 0 for x in g),
                "min_derivative": directed(min(g)),
            }
            for m, g in rows.items()
        ]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    sheet = audit(args.records)
    if args.check:
        expect(
            sheet == (HERE / "tables/ranking.tsv").read_text(encoding="ascii"),
            "derivative",
        )
    else:
        print(sheet, end="")
