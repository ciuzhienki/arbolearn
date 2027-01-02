"""Read the two original streams or check a fresh run without using its clocks as evidence."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from decode import THREE_TENTHS, changed, decode, require
from plan import BLOCKS, jobs

HERE = Path(__file__).resolve().parent
ARCHES = ("aarch64", "x86_64")


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def check_plan():
    frozen = json.loads((HERE / "freeze.json").read_bytes())
    require(
        frozen["sources"] == checksum((HERE / "source.sha256").read_bytes()),
        "source list",
    )
    job_text = "".join("\t".join(map(str, r)) + "\n" for r in jobs())
    require(frozen["jobs"] == checksum(job_text.encode()), "job order")


def estimate(logs):
    require(len(logs) == BLOCKS == 16, "incomplete timing sample")
    values = sorted(logs)
    return tuple(
        math.exp(x) for x in (statistics.median(values), values[3], values[12])
    )


def summary(data):
    rows = []
    for mode in ("sham", "clock"):
        cells = [d[mode] for d in data.values()]
        per_block = [
            statistics.mean(math.log(block[i].ratio) for i in range(4))
            for block in cells
        ]
        cases = [estimate([math.log(c[i].ratio) for c in cells]) for i in range(6)]
        rows.append((mode, "games", *estimate(per_block)))
        rows.extend((mode, i, *timing) for i, timing in enumerate(cases))
    return rows


def allowed(rows):
    table = {(mode, case): values for mode, case, *values in rows}
    return (
        0.97 <= table["sham", "games"][0] <= 1.03
        and table["clock", "games"][2] <= 1.05
        and max(table["clock", i][0] for i in range(4)) <= 1.08
    )


def costs(data):
    for i in range(6):
        windows = [group["clock"][i] for group in data.values()]
        pairs = [pair for window in windows for pair in window.pairs]
        for side in (0, 1):
            subset = [pair[side] for pair in pairs]
            total = sum(w.candidate if side else w.baseline for w in windows)
            yield (
                i,
                "change" if side else "reference",
                len(pairs),
                sum(len(x.moves) for x in subset),
                sum(x.rows for x in subset),
                sum(x.visits for x in subset),
                sum(x.nodes for x in subset),
                sum(x.aux != THREE_TENTHS for x in subset) if i == 5 else "-",
                total,
            )


def deltas(panels):
    for i in range(6):
        left, right = [
            [p for group in panels[arch].values() for p in group["clock"][i].pairs]
            for arch in ARCHES
        ]
        for name, seq in zip(ARCHES, (left, right), strict=True):
            yield name, i, len(seq), *changed(seq)
        for side, label in enumerate(("reference", "change")):
            together = [(a[side], b[side]) for a, b in zip(left, right, strict=True)]
            yield label, i, len(together), *changed(together)


def sheet(header, rows):
    def fmt(x):
        return f"{x:.8f}" if isinstance(x, float) else str(x)

    body = ["\t".join(map(fmt, row)) for row in rows]
    return header.replace(" ", "\t") + "\n" + "".join(row + "\n" for row in body)


def tables(records):
    results = {}
    panels = {}
    raw = []
    decisions = []
    clocks = []
    work = []
    gates = []
    require(
        {p.name for p in records.iterdir()} == {a + ".tsv" for a in ARCHES},
        "stream set",
    )
    for arch in ARCHES:
        source = records / (arch + ".tsv")
        data = source.read_bytes()
        panel, signature = decode(data)
        panels[arch] = panel
        raw.append(f"{checksum(data)}  {source.name}\n")
        decisions.append(f"{signature}  {source.name}\n")
        stats = summary(panel)
        clocks.extend((arch, *r) for r in stats)
        work.extend((arch, *r) for r in costs(panel))
        alerts = [
            str(i)
            for mode, i, b, *_ in stats
            if mode == "clock" and i in (4, 5) and b > 1.10
        ]
        gates.append((arch, int(allowed(stats)), ",".join(alerts) or "-"))
    results["records.sha256"] = "".join(raw)
    results["decisions.sha256"] = "".join(decisions)
    results["timings.tsv"] = sheet("target mode case median fourth thirteenth", clocks)
    results["costs.tsv"] = sheet(
        "target case version units moves rows visits nodes off_constant two_windows_ns",
        work,
    )
    results["gates.tsv"] = sheet(
        "target ordinary_cost diagnostics_over_ten_percent", gates
    )
    results["changes.tsv"] = sheet(
        "contrast case units moves score extra work", deltas(panels)
    )
    return results


def fresh(folder, arch):
    data = b"".join((folder / n).read_bytes() for n, *_ in jobs())
    decoded, signature = decode(data)
    known = (HERE / "decisions.sha256").read_text().splitlines()
    require(f"{signature}  {arch}.tsv" in known, "different decisions or work")
    print(sheet("mode case median fourth thirteenth", summary(decoded)), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--records", type=Path)
    group.add_argument("--fresh", type=Path)
    parser.add_argument("--arch", choices=ARCHES)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    check_plan()
    if args.fresh:
        if not args.arch or args.write:
            parser.error(
                "a fresh run requires --arch and cannot update registered tables"
            )
        fresh(args.fresh, args.arch)
    else:
        outputs = tables(args.records)
        if args.write:
            args.write.mkdir()
        for name, text in outputs.items():
            if args.write:
                (args.write / name).write_text(text)
            else:
                require((HERE / name).read_bytes() == text.encode(), name)
        print(outputs["gates.tsv"], end="")
