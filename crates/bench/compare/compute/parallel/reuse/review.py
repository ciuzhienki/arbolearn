"""Check the input identities, complete schedules, work counts, and paired summaries."""

import argparse
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

import build

# States, actions, outcomes, level boundaries, statically shared actions, and regular outcome width.
SHAPES = {
    "local": (61, 588, 588, 7, 144, 1),
    "fleet": (256, 12288, 98304, 5, 4096, 8),
    "last": (128, 4096, 32768, 3, 4096, 8),
    "depot": (129, 4160, 32832, 4, 4160, 8),
    "mixed": (192, 6176, 49184, 4, 2080, 8),
}
ARMS = ("prior", "max", "forward", "reverse", "serial", "plain", "static", "equal")
ENTRIES = ("warm", "table", "street")
PEAKS = ("reverse", "serial", "static", "equal", "repack")
PAIRS = (
    ("serial", "static"),
    ("plain", "static"),
    ("serial", "equal"),
    ("static", "equal"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def group_order(epoch, scene, entry):
    shift = epoch + 3 * scene + 5 * entry
    order = [ARMS[(shift + j) % 8] for j in (0, 1, -1, 2, -2, 3, -3, 4)]
    if entry:
        order.insert(shift % 9, "repack")
    return order


def consume(rows):
    line = next(rows, None)
    require(line is not None, "truncated schedule")
    return line.split("\t")


def setup(name, fields):
    s, a, e, dist, rows, pack, last, terms, j, k, probes = map(int, fields)
    count, choices, outcomes, _, final, width = SHAPES[name]
    require(
        (s, a, e) == (count, choices, outcomes) and min(dist, rows, pack) > 0,
        "shape or setup time",
    )
    require(
        (last, terms) == (final, e - (a - final) * width),
        "static schedule",
    )
    require(last <= j <= a and (j - last) * width == k - terms, "shared actions")
    require(k - terms + a - j <= probes <= e - terms, "probe count")
    if name in ("last", "depot"):
        require(k == e, "lost guaranteed shared scores")
    if name == "mixed":
        require(k >= terms + 12800, "missed forced returns")
    return dist, rows, pack, terms, k, probes


def parse(lines, epochs):
    samples = defaultdict(list)
    phases = defaultdict(list)
    rows = iter(lines)
    names = tuple(SHAPES)
    for epoch in epochs:
        scenes = [(offset + epoch) % 4 for offset in (0, 1, 3, 2)]
        scenes.insert(epoch % 5, 4)
        for scene in scenes:
            name = names[scene]
            header = consume(rows)
            require(header[:3] == ["setup", str(epoch), name], "block order")
            phases[name].append(setup(name, header[3:]))
            for k in range(3):
                index = (k + epoch + scene) % 3
                entry = ENTRIES[index]
                n = 8 if index != 2 and scene == 0 else 1
                for pos, arm in enumerate(group_order(epoch, scene, index)):
                    row = consume(rows)
                    require(
                        row[:-1]
                        == ["time", str(epoch), name, entry, str(pos), arm, str(n)],
                        "arm order",
                    )
                    elapsed = int(row[-1])
                    require(elapsed > 0, "zero time")
                    samples[name, entry, arm].append(elapsed / n)
    require(next(rows, None) is None, "extra rows")
    return samples, phases


def memory(lines):
    rows = iter(lines)
    observed = defaultdict(list)
    for epoch in range(5):
        for name in SHAPES:
            for entry in ENTRIES[1:]:
                for position in range(5):
                    arm = PEAKS[(position + epoch) % len(PEAKS)]
                    row = consume(rows)
                    require(
                        row[:-1] == ["peak", str(epoch), name, entry, arm], "peak order"
                    )
                    peak = int(row[-1])
                    require(peak > 0, "missing high water mark")
                    observed[name, entry, arm].append(peak)
    require(next(rows, None) is None, "extra peaks")
    return observed


def paired(x, y):
    require(len(x) == len(y) == 24, "expected 24 pairs")
    ratios = sorted(a / b for a, b in zip(x, y, strict=True))
    return median(ratios), ratios[3], ratios[-4]


def passes(pair):
    return pair[0] >= 1.05 and pair[1] > 1


def size(name):
    s, a, e, b, _, _ = SHAPES[name]
    return (
        8 * (b + 4 * s + 2 * a + 4 * e),
        8 * (b + 2 + 4 * s + 3 * a + 4 * e),
        8 * (3 * s + 2 * a),
    )


def table(header, rows):
    return (
        header.replace(" ", "\t")
        + "\n"
        + "".join("\t".join(map(str, row)) + "\n" for row in rows)
    ).encode()


def summarize(samples, phases, peaks):
    prices, ratios, work, memory_rows = [], [], [], []
    for name in SHAPES:
        med = [median(col) for col in zip(*phases[name], strict=True)]
        work.append((name, *size(name), *med))
        for entry in ENTRIES:
            arms = list(ARMS)
            if entry != "warm":
                arms.append("repack")
                memory_rows.append(
                    (name, entry, *(median(peaks[name, entry, a]) for a in PEAKS))
                )
            for arm in arms:
                times = samples[name, entry, arm]
                prices.append(
                    (
                        name,
                        entry,
                        arm,
                        median(times),
                        sorted(times)[ceil(0.9 * len(times)) - 1],
                    )
                )
            contrasts = {
                (a, b): paired(samples[name, entry, a], samples[name, entry, b])
                for a, b in PAIRS
            }
            for (a, b), pair in contrasts.items():
                eligible = all(passes(v) for (_, k), v in contrasts.items() if k == b)
                if b == "equal":
                    eligible = eligible and any(r[4] > r[3] for r in phases[name])
                ratios.append(
                    (name, entry, a, b, *(f"{x:.6f}" for x in pair), int(eligible))
                )
    return {
        "latency.tsv": table("case entry arm median_ns p90_ns", prices),
        "ratios.tsv": table(
            "case entry control candidate median lower upper both", ratios
        ),
        "costs.tsv": table(
            "case rows_bytes graph_bytes output_bytes distance_ns rows_ns pack_ns static_terms equal_terms probes",
            work,
        ),
        "memory.tsv": table(
            "case entry reverse_kib serial_kib static_kib equal_kib repack_kib",
            memory_rows,
        ),
    }


def review(records, pilot=False):
    meta = json.loads((records / "run.json").read_bytes())
    require(meta["mode"] == ("pilot" if pilot else "bench"), "wrong stage")
    require(meta["inputs"] == build.inputs(), "changed sources")
    require(len(meta["affinity"]) == 1 and meta["elapsed"] > 0, "invalid run metadata")
    expected = {"blocks.tsv"} if pilot else {"blocks.tsv", "peaks.tsv"}
    require(set(meta["records"]) == expected, "missing record files")
    for file in expected:
        require(meta["records"][file] == build.digest(records / file), "record digest")
    samples, phases = parse(
        (records / "blocks.tsv").read_text().splitlines(), [24] if pilot else range(24)
    )
    if pilot:
        return {}
    require(meta["peak_elapsed"] > 0, "missing peak batch time")
    peaks = memory((records / "peaks.tsv").read_text().splitlines())
    return summarize(samples, phases, peaks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, data in review(args.records, args.pilot).items():
        target = build.HERE / name
        if args.write:
            with target.open("xb") as f:
                f.write(data)
        else:
            require(target.read_bytes() == data, f"changed {name}")
    print("Pilot checked" if args.pilot else "Complete paired comparison checked")


if __name__ == "__main__":
    main()
