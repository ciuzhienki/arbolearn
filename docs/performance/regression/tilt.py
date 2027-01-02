"""Recompute the table, deep probabilities, and binary decisions. Python standard library."""

import csv
import math
import struct
from pathlib import Path
from statistics import median


def rows(name):
    with Path(__file__).with_name(name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def unpack(n):
    return struct.unpack("<f", struct.pack("<I", n))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def single(x):
    return unpack(bits(x))


def fingerprint(states, field):
    # The probe hashed the widened probabilities of all 256 CUDA roots.
    acc = 0xCBF29CE484222325
    for i in range(256):
        for slot in states[i % 17]:
            for byte in struct.pack("<d", unpack(slot[field])):
                acc = (acc ^ byte) * 0x100000001B3 % (1 << 64)
    return f"{acc:016x}"


def deep():
    data = [{k: int(v) for k, v in row.items()} for row in rows("tilt-slots.csv")]
    assert [(r["state"], r["slot"]) for r in data] == [
        (s, j) for s in range(17) for j in range(5)
    ]
    states = [data[i : i + 5] for i in range(0, len(data), 5)]
    tiny = changed = entries = 0
    for s, group in enumerate(states):
        assert sum(r["visits"] for r in group) == 256
        top = max(unpack(r["q"]) for r in group)
        root = single(math.sqrt(max(r["visits"] for r in group)))
        weights = []
        for r in group:
            scale = single(root / unpack(r["sigma"]))
            gap = single(single(unpack(r["q"]) - top) * scale)
            assert gap == unpack(r["gap"])
            weights.append(unpack(r["prior"]) * math.exp(gap))
        mass = math.fsum(weights)
        for r, w in zip(group, weights):
            target = bits(w / mass)
            if w < 2.0**-126:
                tiny += 1
                assert r["repaired"] == target
            if r["original"] != r["repaired"]:
                assert w < 2.0**-126 and abs(r["original"] - target) in (1, 2)
                changed += 1
                entries += len(range(s, 256, 17))
    print(
        f"deep: {tiny} tiny products, {changed} changed slots, {entries} changes with repeats"
    )
    return fingerprint(states, "original"), fingerprint(states, "repaired")


def binary():
    e = math.exp(-105)
    assert single(e) == 0.0
    for prior in (single(1e-35), unpack(1)):
        p = e / (e + prior)
        print(f"prior={prior:.6g}: p1={p:.11g}, policy value={-p:.11g}")
    # The older builds used units of 2^-149. The guard restores the original gap.
    for peak, gap, counts in [
        (133, unpack(0xC2C5CC7F), (2, 1)),
        (1, -105.0, (8539, 1527)),
    ]:
        tail = math.exp(gap) * 2**149
        prior = unpack(peak)
        restored = math.exp(gap)
        decisions = []
        for name, numerator, weight, mass in [
            ("high", peak, single(tail), single(peak + single(tail))),
            ("compact", peak, single(tail), peak + single(tail)),
            ("guard", prior, restored, prior + restored),
        ]:
            p, q = single(numerator / mass), single(weight / mass)
            if name == "guard":
                assert (p, q) == (
                    single(peak / (peak + tail)),
                    single(tail / (peak + tail)),
                )
            n = sum(counts) + 1
            left, right = single(n * p) - counts[0], single(n * q) - counts[1]
            decisions.append(int(right >= left))
            print(
                f"{counts} {name}: p1={q:.11g}, deficits=({left}, {right}), slot={int(right >= left)}"
            )
        assert decisions == ([0, 1, 1] if peak == 133 else [1, 0, 1])


def mixed():
    # Six supported actions. Four additions are exact halfway cases in f32.
    first, small = 0.25, 2.0**-26
    last = 0.75 - 4 * small
    assert single(last) == last
    tail = last * math.exp(-88)
    assert single(last * single(math.exp(-88))) < 2.0**-126
    for terms, error in [([first] + [small] * 4, 3), ([small] * 4 + [first], 0)]:
        mass = 0.0
        for w in terms:
            mass = single(mass + w)
        actual = bits(tail / (mass + tail))
        reference = bits(tail / math.fsum([*terms, tail]))
        assert actual - reference == error
        print(f"mixed: f32 sum={mass}, tail bits={actual}, reference={reference}")


def timing(original, repaired):
    data = rows("tilt.csv")
    indexed = {(r["case"], r["build"], int(r["block"])): r for r in data}
    assert len(indexed) == len(data) == 80
    print("compact time in ms and paired latency change against high")
    for case in ("binary", "short", "irregular", "wide", "deep"):
        summary = []
        for field in ("median_ns", "p95_ns"):
            current, deltas = [], []
            for block in range(1, 5):
                a = indexed[case, "compact", block]
                b = indexed[case, "high", block]
                current.append(int(a[field]) / 1e6)
                deltas.append(int(a[field]) / int(b[field]) - 1)
            if case == "wide":
                assert max(deltas) < 0
            summary.append(f"{median(current):.3f} ({median(deltas):+.2%})")
        print(case, *summary)
        if case == "wide":
            vs_old = [
                int(indexed[case, "compact", i]["median_ns"])
                / int(indexed[case, "orig", i]["median_ns"])
                - 1
                for i in range(1, 5)
            ]
            print(f"  wide median vs orig: {median(vs_old):+.2%}")
        if case == "binary":
            drift = max(
                float(r["first8_ns"]) / float(r["last8_ns"]) - 1
                for r in data
                if r["case"] == case and r["build"] == "compact"
            )
            print(f"  binary maximum first vs last eight: {drift:+.1%}")
        for r in (item for item in data if item["case"] == case):
            expected = indexed[case, "compact", 1]["improved"]
            if case == "deep":
                expected = original if r["build"] == "orig" else repaired
            assert r["improved"] == expected
    follow_up(indexed)


def follow_up(first):
    data = rows("tilt-guard.csv")
    pairs = [(1, 2), (4, 3), (6, 5), (7, 8)]
    order = {
        run: build for pair in pairs for run, build in zip(pair, ("compact", "guard"))
    }
    indexed = {}
    for r in data:
        run, case = int(r["run"]), r["case"]
        assert r["build"] == order[run]
        previous = first[case, "compact", 1]
        assert all(r[k] == previous[k] for k in ("improved", "tree_bytes"))
        times = sorted(map(int, r["samples_ns"].split()))
        assert len(times) == 67 and times[0] > 0
        indexed[case, run] = (
            times[33],
            times[63],
            int(previous["roots"]) * 67e9 / sum(times),
        )
    assert len(data) == len(indexed) == 40
    print("compact and guard milliseconds, paired latency and throughput changes")
    for case in ("binary", "short", "irregular", "wide", "deep"):
        old = [indexed[case, a] for a, _ in pairs]
        new = [indexed[case, b] for _, b in pairs]
        ms = [
            f"{median(r[i] for r in build) / 1e6:.3f}"
            for build in (old, new)
            for i in (0, 1)
        ]
        deltas = [[b[i] / a[i] - 1 for a, b in zip(old, new)] for i in range(3)]
        print(case, *ms, *(f"{median(r):+.2%}" for r in deltas))
        if case == "binary":
            print("  P95 changes by pair", *(f"{d:+.2%}" for d in deltas[1]))


if __name__ == "__main__":
    binary()
    mixed()
    timing(*deep())
