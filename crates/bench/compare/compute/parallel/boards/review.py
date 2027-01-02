"""Check the committed records without calling a network. Regenerate every summary."""

import argparse
import csv
import io
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import metrics
import outcomes
import replay
import timing
from positions import expect

ROOT = Path(__file__).resolve().parent


def render(value):
    if isinstance(value, float):
        expect(math.isfinite(value), "nonfinite result")
        # Suppress binary64 noise around a mathematical zero in the summaries.
        return "0" if abs(value) < 1e-15 else format(value, ".9g")
    return str(value)


def table(rows):
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    keys = list(rows[0])
    writer.writerow(keys)
    for row in rows:
        expect(list(row) == keys, "column order")
        writer.writerow(render(a) for a in row.values())
    return stream.getvalue().encode()


def compose(calls, panels, meta, count, device):
    measured, delivery = timing.delivery(calls, meta)
    diagnostics, decisions = outcomes.analyze(panels)
    total = timing.session(meta, count, device)
    served = total["session"][0]["service"]
    expect(
        sum(c["requests"] for c in measured["service"] if c["phase"] == "all")
        == served,
        "missing costs",
    )
    data = {**measured, **diagnostics, **total, "gates": [{**delivery, **decisions}]}
    return {name + ".tsv": table(rows) for name, rows in data.items()}


def compare(tables, directory):
    expect(directory.is_dir(), "missing summaries")
    expect(set(tables) == {p.name for p in directory.iterdir()}, "summary inventory")
    for name, blob in tables.items():
        expect((directory / name).read_bytes() == blob, "summary mismatch in " + name)


def regenerate(records, workers, key):
    expect(1 <= workers <= 16, "worker count")
    calls, dense, meta, count, device = replay.read(records, key)
    items = sorted(dense.items())
    if workers == 1:
        rows = list(map(metrics.menu, items))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(metrics.menu, items))
    return compose(calls, list(chain.from_iterable(rows)), meta, count, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    key = bytes.fromhex((ROOT / "reveal.txt").read_text())
    summary = regenerate(args.records, args.jobs, key)
    if args.output is not None:
        args.output.mkdir()
        for name, content in summary.items():
            (args.output / name).write_bytes(content)
    else:
        compare(summary, ROOT / "tables")
    print(summary["gates.tsv"].decode(), end="")
