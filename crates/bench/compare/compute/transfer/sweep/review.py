"""Verify the original timing records and rebuild their paired summaries."""

import argparse
import hashlib
import math
import struct
from pathlib import Path
from statistics import median

from build import HERE, sources
from repeat import inputs

# Live states, terminals, branching factor for the timing budget, largest SCC.
MODELS = {
    "chain128": (128, 1, 1, 1),
    "chain512": (512, 1, 1, 1),
    "retry": (128, 1, 2, 1),
    "lake4": (11, 5, 3, 11),
    "lake8": (53, 11, 3, 53),
    "mix8": (32, 0, 8, 32),
    "mix32": (32, 0, 32, 32),
    "islands": (256, 1, 1, 1),
    "ring": (256, 1, 1, 256),
    "service": (128, 1, 2, 128),
    "replace": (128, 1, 2, 128),
    "dense": (128, 1, 128, 127),
}
RISK = {"lake4", "lake8", "mix8", "mix32", "dense", "replace"}
BENEFIT = {("lake8", 4), ("service", 4096)}
HOSTS = ("pilot", "native", "arm")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def line(*xs):
    return "\t".join(str(x) for x in xs) + "\n"


def header(columns):
    return [line(*columns.split())]


def statistic(ratios):
    require(len(ratios) in (12, 24), "paired sample count")
    require(all(math.isfinite(x) and x > 0 for x in ratios), "nonpositive time")
    blocks = [median(ratios[i : i + 6]) for i in range(0, len(ratios), 6)]
    low, high = ("-", "-")
    if len(ratios) == 24:
        low, high = sorted(ratios)[3], sorted(ratios)[20]
    else:
        blocks += ["-", "-"]
    return [median(ratios), low, high, min(ratios), max(ratios), *blocks]


def gate(model, limit, med, low):
    if (model, limit) in BENEFIT:
        return "gain", low >= 1.2
    if model in RISK:
        return "loss", med >= 1 / 1.05 and low >= 0.9
    return "-", True


def work(model, limit, fields):
    live, terminals, fanout, largest = MODELS[model]
    n, budget, repeats, sweeps = map(int, fields[1:5])
    residual, gap = float(fields[5]), float(fields[9])
    native, candidate, topo = map(int, fields[6:9])
    parents, extra, packed, component = map(int, fields[10:14])
    require((fields[0], n, budget, component) == (model, live, limit, largest), "case")
    require(0 < sweeps <= limit and 0 <= residual < math.inf, "invalid stop")
    require((sweeps == limit or residual <= 1e-10) and 0 <= gap < math.inf, "residual")
    if limit == 4096:
        require(residual <= 1e-10 and gap <= 2e-8, "full limit")
    require(native == live * (1 + sweeps), "full backup count")
    require(live <= candidate <= native and topo >= live, "backup counts")
    require((parents == 0) == (packed == 0) and extra >= 0, "memory counters")
    if limit == 1:
        require(native == candidate and not (parents or extra or packed), "short solve")
    if packed:
        require(packed % 8 == 0 and packed >= 8 * (n + terminals + 1), "offsets")
    if model.startswith("chain"):
        require(sweeps == min(limit, live) and topo == live, "chain depth")
        expected = native if limit == 1 else live + min(sweeps, live - 1)
        require(candidate == expected, "chain wave")
    if model in ("ring", "islands") and limit > 1:
        # All rows change once. Only the annuity changes from the second sweep on.
        count = 2 if model == "ring" else 1
        require(candidate == 2 * live + (sweeps - 1) * count, "active tail")
    return repeats, residual, parents + extra, fanout


def detail(row, model, limit, residual):
    key, name, number, size, bits, data = row
    require((key, name, int(number)) == ("result", model, limit), "solution key")
    require(bits == struct.pack(">d", residual).hex(), "residual bits")
    live, terminals, *_ = MODELS[model]
    require(len(data) == 18 * (live + terminals) and int(size) > 0, "table size")
    actions = []
    for i in range(0, len(data), 18):
        value = struct.unpack(">d", bytes.fromhex(data[i : i + 16]))[0]
        action = int(data[i + 16 : i + 18], 16)
        require(math.isfinite(value) and (action <= 3 or action == 255), "solution")
        if action == 255:
            require(data[i : i + 16] == "0" * 16, "terminal")
        actions.append(action)
    require(actions.count(255) == terminals, "terminal count")
    return int(size)


def fmt(x):
    return f"{x:.6f}" if isinstance(x, float) else x


def review(records):
    timings = header(
        "host model limit reference calls ns_reference ns_sparse median "
        "low high min max block1 block2 block3 block4"
    )
    costs = header(
        "model limit live sweeps residual native sparse topological max_gap "
        "largest_component table_B reverse_B scratch_B encoded_B"
    )
    gates = header("host model limit timing_test timing_pass memory_pass")
    seen = {}
    solutions = {}
    failures = []
    for host in HOSTS:
        pilot = host == "pilot"
        rows = iter(
            x.split("\t") for x in (records / f"{host}.tsv").read_text().splitlines()
        )
        for model in list(MODELS)[: 9 if pilot else 12]:
            for limit in (1, 4, 4096):
                key = (model, limit)
                result = None if pilot else next(rows, [])
                group = [next(rows, []) for _ in range(12 if pilot else 24)]
                first = group[0]
                for i, row in enumerate(group):
                    require(
                        len(row) == 18 and row[:14] == first[:14] and int(row[14]) == i,
                        "missing or reordered pair",
                    )
                calls, residual, memory, fanout = work(model, limit, first)
                fixed = first[:3] + first[4:14]
                require(seen.setdefault(key, fixed) == fixed, "counter mismatch")
                repeats = (32768 if pilot else 131072) // (
                    int(first[1]) * fanout * limit
                )
                require(calls == max(1 if pilot else 3, repeats), "incorrect calls")
                if not pilot:
                    size = detail(result, model, limit, residual)
                    require(
                        solutions.setdefault(key, result) == result, "CPU bit mismatch"
                    )
                    if host == "native":
                        costs.append(
                            line(
                                *key,
                                first[1],
                                *first[4:10],
                                first[13],
                                size,
                                *first[10:13],
                            )
                        )
                times = [[int(x) for x in row[-3:]] for row in group]
                require(all(x > 0 for t in times for x in t), "timer")
                for idx, label in [(0, "native"), (2, "topological")]:
                    stats = statistic([t[idx] / t[1] for t in times])
                    ns = [median(t[j] for t in times) / calls for j in (idx, 1)]
                    timings.append(
                        line(host, *key, label, calls, *map(fmt, [*ns, *stats]))
                    )
                    if idx == 0 and not pilot:
                        test, passed = gate(*key, *stats[:2])
                        gates.append(
                            line(host, *key, test, int(passed), int(memory <= size))
                        )
                        if not passed or memory > size:
                            failures.append((host, *key))
        require(next(rows, None) is None, "unexpected records")
    print(
        f"Compared 36 paired solutions and 2,052 timing triples. Failed gates {failures}"
    )
    return {"timings.tsv": timings, "costs.tsv": costs, "gates.tsv": gates}


def deterministic(data):
    # Preserve every byte of the solution records. Drop just the three clocks from each timing triple.
    fixed = b"".join(
        (row if row.startswith(b"result\t") else row.rsplit(b"\t", 3)[0]) + b"\n"
        for row in data.splitlines()
    )
    return hashlib.sha256(fixed).hexdigest()


def verify(records, fresh):
    list(sources())
    require("".join(inputs()) == (HERE / "repeat.sha256").read_text(), "source changes")
    names = [f"{host}.tsv" for host in HOSTS]
    require({p.name for p in records.iterdir()} == set(names), "record set")
    digests = []
    for name in names:
        data = (records / name).read_bytes()
        expected = (
            "b5791042f0183bc0958e55958512e9328e9388ae0db85a23dbda5168de2483bf"
            if name == "pilot.tsv"
            else "4f565dd1efa2066cea0aacd86d952bb4419d82e816e0d3d50d178ece920df949"
        )
        require(
            deterministic(data) == expected, f"changed deterministic fields in {name}"
        )
        digests.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    if not fresh:
        require(
            (HERE / "records.sha256").read_text() == "".join(digests),
            "record hash mismatch",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--fresh", type=Path, help="write new timings into a new directory"
    )
    args = parser.parse_args()
    verify(args.records, args.fresh is not None)
    if args.fresh:
        args.fresh.mkdir(parents=True)
    for name, rows in review(args.records).items():
        text = "".join(rows)
        if args.fresh:
            (args.fresh / name).write_text(text)
        if not args.fresh or name == "costs.tsv":
            require(text == (HERE / name).read_text(), f"summary mismatch {name}")


if __name__ == "__main__":
    main()
