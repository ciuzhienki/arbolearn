"""Rebuild both comparisons without a CUDA runtime, recompilation or training."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import jobs
from compact.collect_scalar import startup
from jobs import requests, require, verify_inputs
from records import row
from report import build, table
from stress.compare import report as stress_report

HERE = Path(__file__).resolve().parent


def check_starts(path, entries):
    spec = list(startup(entries))
    group = defaultdict(list)
    combined = defaultdict(list)
    with path.open() as stream:
        for a, b in zip(spec[::2], spec[1::2], strict=True):
            values = {}
            for s in (a, b):
                first, second = row(stream, ["cold", s[0], str(s[-1])], 5)
                require(min(int(first), int(second)) > 0, "invalid startup time")
                values[s[-1]] = int(first) / 1e6
            pair = values[0], values[1], values[1] / values[0]
            group[a[0]].append(pair)
            combined[f"planes{a[4]}"].append(pair)
        require(not stream.read(1), "extra startup rows")
    for name, items in sorted((group | combined).items()):
        previous, local, ratios = zip(*items, strict=True)
        gate = str(int(median(ratios) <= 1.10)) if name == "planes5" else "-"
        yield (
            name,
            len(items),
            median(previous),
            median(local),
            median(ratios),
            min(ratios),
            max(ratios),
            gate,
        )


def products(records):
    baseline = jobs.HERE
    try:
        first = verify_inputs()
        earlier, _ = build(records / "staged")
        jobs.HERE = HERE / "compact"
        key = verify_inputs()
        require(key != first, "expected an independent key")
        compact, _ = build(records / "scalar")
        compact["first"] = table(
            "sample pairs old_ms local_ms ratio min_ratio max_ratio gate",
            check_starts(records / "scalar/startup.tsv", requests(key)),
        )
        print(compact["first"].strip())
    finally:
        jobs.HERE = baseline
    return {
        Path("tables"): earlier,
        Path("compact/tables"): compact,
        Path("stress"): {"matrix": stress_report(records / "stress")},
    }


def publish(tables, output):
    for name, members in tables.items():
        folder = (output or HERE) / name
        if output:
            folder.mkdir(parents=True)
        else:
            expected = {f"{stem}.tsv" for stem in members}
            require(
                {p.name for p in folder.glob("*.tsv")} == expected,
                f"wrong table set {folder}",
            )
        for stem, text in members.items():
            path = folder / f"{stem}.tsv"
            if output:
                with path.open("x") as out:
                    out.write(text)
            else:
                require(path.read_bytes() == text.encode(), f"changed table {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", action="store_true")
    options = parser.parse_args()
    publish(products(options.records), options.output)
