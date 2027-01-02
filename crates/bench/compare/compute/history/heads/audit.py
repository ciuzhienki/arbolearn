# usage: python3 -BS audit.py --records DIRECTORY
"""Recompute the registered decisions, then decompose elapsed times descriptively."""

import argparse
import csv
import json
from decimal import Decimal as D
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ("Cliff", "Lake", "Inventory")


def mean(rows, modes, interval):
    selected = [D(interval(*r[1:4])).ln() for r in rows if r[0] in modes]
    return (sum(selected) / len(selected)).exp() / 10**6


def split(data, summary):
    def total(group, sample=data):
        return mean(sample, group, lambda _, __, end: end)

    totals = [total(k) for k in ("C", "F", "AB", "O")]
    ratios = [v / totals[-1] for v in totals[:-1]]
    sham = total("A") / total("B")
    halves = [total("AB", group) / total("O", group) for group in (data[:5], data[5:])]
    for name, value in zip(
        ("cursor", "fresh", "cache", "sham", "first", "second"),
        (*ratios, sham, *halves),
        strict=True,
    ):
        if f"{value:.5f}" != summary[name]:
            raise ValueError("geometric ratio mismatch")
    good = min(ratios[1:]) >= D("1.05")
    control = min(ratios) * D("1.1") >= 1 and max(sham, 1 / sham) <= D("1.05")
    if [int(summary[k]) for k in ("advantage", "control")] != [good, control]:
        raise ValueError("gate mismatch")

    def learn(group):
        return mean(data, group, lambda a, b, _: b - a)

    timed = [
        *totals,
        *(mean(data, k, lambda a, _b, _t: a) for k in ("AB", "O")),
        *(learn(k) for k in ("AB", "O")),
        *(mean(data, k, lambda _a, b, t: t - b) for k in ("AB", "O")),
    ]
    return [
        *(f"{t:.4f}" for t in timed),
        f"{learn('AB') / learn('O'):.5f}",
        f"{learn('A') / learn('B'):.5f}",
    ]


def review(folder):
    with (HERE / "summary.tsv").open() as handle:
        summary = list(csv.DictReader(handle, delimiter="\t"))
    if len(summary) != 6:
        raise ValueError("expected six conditions")
    print(
        "period task cursor_ms fresh_ms cache_ms owner_ms prep_cache_ms prep_owner_ms steps_cache_ms steps_owner_ms finish_cache_ms finish_owner_ms steps_ratio steps_sham process_ns cpu_ns".replace(
            " ", "\t"
        )
    )
    for i, row in enumerate(summary):
        raw = json.loads((folder / f"case{i}.json").read_bytes())
        start = i - i % 3
        group = summary[start : start + 3]
        passed = (
            all(int(y["control"]) for y in group)
            and sum(int(y["advantage"]) for y in group) >= 2
        )
        period = 2 if i < 3 else 7
        if (row["task"], int(row["period"]), int(row["advance"])) != (
            NAMES[i % 3],
            period,
            passed,
        ):
            raise ValueError("condition or decision")
        if (
            raw["case"] != i
            or raw["config"]["period"] != period
            or raw["config"]["task"] != i % 3
        ):
            raise ValueError("misaligned record")
        print(
            period,
            row["task"],
            *split(raw["data"], row),
            raw["elapsed_ns"],
            raw["cpu_ns"],
            sep="\t",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    review(parser.parse_args().records)
