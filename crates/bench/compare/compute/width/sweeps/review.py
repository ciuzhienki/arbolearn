"""Validate all measured work and compare fresh decisions with archived bits."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import struct
import subprocess
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CASES = [
    "lake",
    "lake16",
    "stock",
    "stock16",
    "dispatch",
    "dispatch16",
    "one",
    "two",
    "three",
    "zero",
    "unit",
    "variable",
    "all2",
    "all32",
    "pair",
    "split",
    "offset",
    "aa",
]
REPEATS = dict(
    zip(CASES, (2, 2, 1, 1, 8, 8, 16, 16, 16, 16, 4, 2, 4, 1, 1, 1, 1, 1), strict=True)
)
HEADER = [
    "panel",
    "index",
    "seed",
    "order",
    "case",
    "repeats",
    "layout",
    "observations",
    "states",
    "live",
    "legal",
    "terms",
    "sweeps",
    "residual",
    "q",
    "edges",
    "inspect",
    "reads",
    "values",
    "actions",
    "t0_ns",
    "t1_ns",
    "t2_ns",
    "t3_ns",
    "dag_ns",
]
CLOCKS = {"t0_ns", "t1_ns", "t2_ns", "t3_ns", "dag_ns"}
COLUMNS = [key for key in HEADER if key not in CLOCKS]


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((HERE / name).read_bytes())


def jobs():
    reveal = read("salts.json")
    lock = read("commitments.json")
    rows = {}
    for panel in "ab":
        salt = reveal[panel]
        require(
            len(salt) == 64
            and bytes.fromhex(salt).hex() == salt
            and digest(salt.encode()) == lock[panel],
            "salt",
        )
        for index in range(32):
            raw = f"sweep:v1:{panel}:{salt}:{index}".encode()
            rows[panel, index] = int.from_bytes(
                hashlib.sha256(raw).digest()[:8], "little"
            )
    require(len(set(rows.values())) == 64, "duplicate seed")
    return rows


def schedule():
    return "".join(f"{p} {i} {seed}\n" for (p, i), seed in jobs().items()).encode()


def stable(rows):
    return "".join(
        "\t".join(row[key] for key in COLUMNS) + "\n" for row in rows
    ).encode()


def number(value):
    require(len(value) == 16, "wrong bit length")
    x = struct.unpack(">d", bytes.fromhex(value))[0]
    require(math.isfinite(x), "invalid numeric output")
    return x


def validate(row, panel, index, seed, order):
    case = row["case"]
    require(
        (row["panel"], int(row["index"]), int(row["seed"]), int(row["order"]))
        == (panel, index, seed, order),
        "job order",
    )
    require(case in REPEATS and int(row["repeats"]) == REPEATS[case], "case")
    require(
        row["layout"] == ("baab" if (index % 2) ^ (panel == "b") else "abba"),
        "clock order",
    )
    if case.startswith("lake"):
        size = (64, 53, 212, 4)
    elif case.startswith("dispatch"):
        size = (153, 152, 816, 48)
    elif case in {"all2", "all32", "split", "pair", "offset"}:
        width = 2 if case == "all2" else 32
        size = (32, 32, 32 * width, width)
    else:
        size = (24, 24, 576, 24)
    states, live, legal, width = size
    require(
        tuple(int(row[k]) for k in ("states", "live", "legal")) == size[:3], "model"
    )
    fitted = case.endswith("16") or case in {
        "one",
        "two",
        "three",
        "zero",
        "unit",
        "aa",
    }
    require(int(row["observations"]) == (16 * legal if fitted else 0), "fit")
    terms = int(row["terms"])
    require(legal <= terms <= 3 * legal, "outcomes")
    values = list(map(number, row["values"].split(",")))
    actions = row["actions"].split(",")
    require(
        len(values) == len(actions) == states and actions.count("-") == states - live,
        "outputs",
    )
    for state, (x, a) in enumerate(zip(values, actions, strict=True)):
        if a == "-":
            require(x == 0.0, "terminal")
        else:
            require(
                0
                <= int(a)
                < (3 if case.startswith("dispatch") and state >= 8 else width),
                "illegal action",
            )
    residual = number(row["residual"])
    limit = {"one": 1, "two": 2, "three": 3, "unit": 32}.get(case, 1024)
    sweeps = int(row["sweeps"])
    require(
        0 <= sweeps <= limit
        and residual >= 0
        and (sweeps == limit or residual <= (0.0 if case == "unit" else 1e-12)),
        "stop rule",
    )
    if case.startswith("dispatch"):
        require(sweeps <= 4 and residual == 0.0, "dispatch depth")
    active = sweeps >= 1 and limit > 2 and case != "zero"
    require(
        int(row["inspect"]) == legal * active and int(row["reads"]) == terms * active,
        "inspection",
    )
    q = int(row["q"])
    edges = int(row["edges"])
    passes = sweeps + 1
    full = 2 if active else passes
    require(legal * full + live * (passes - full) <= q <= legal * passes, "score count")
    require(
        terms * full + live * (passes - full) <= edges <= terms * passes
        and q <= edges <= 3 * q,
        "edge count",
    )
    require((q == legal * passes) == (edges == terms * passes), "missing score")
    require(all(int(row[k]) > 0 for k in CLOCKS - {"dag_ns"}), "clock")
    require(
        (
            int(row["dag_ns"]) > 0
            if case.startswith("dispatch")
            else int(row["dag_ns"]) == 0
        ),
        "DAG clock",
    )


def parse(data):
    stream = csv.DictReader(io.StringIO(data.decode("ascii")), delimiter="\t")
    require(stream.fieldnames == HEADER, "header")
    rows = list(stream)
    require(
        len(rows) == len(CASES) * 64
        and all(set(r) == set(HEADER) and None not in r.values() for r in rows),
        "row count",
    )
    groups = {(p, c): [] for p in "ab" for c in CASES}
    for i, ((panel, index), seed) in enumerate(jobs().items()):
        chunk = rows[i * len(CASES) : (i + 1) * len(CASES)]
        require({row["case"] for row in chunk} == set(CASES), "group completeness")
        for order, row in enumerate(chunk):
            validate(row, panel, index, seed, order)
            groups[panel, row["case"]].append(row)
    return groups, digest(stable(rows))


def paired(row):
    a, b, c, d = (int(row[f"t{i}_ns"]) for i in range(4))
    x, y = a + d, b + c
    return (x, y) if row["layout"] == "abba" else (y, x)


def bounds(ratios):
    require(len(ratios) == 32, "32 complete groups required")
    ordered = sorted(ratios)
    return ordered[6], median(ordered), ordered[25]


def analyze(groups):
    timing = [
        "panel case us_base us_test median low high pooled worst worst_group slower at_least_10pct_slower order_abba order_baab block0 block1 block2 block3 dag_us gate".replace(
            " ", "\t"
        )
    ]
    work = [
        "panel case inputs live_states passes original_q candidate_q inspection_laws original_edges candidate_edges inspected_edges extra_bytes".replace(
            " ", "\t"
        )
    ]
    for (panel, case), rows in groups.items():
        samples = list(map(paired, rows))
        ratios = [y / x for x, y in samples]
        low, mid, high = bounds(ratios)
        block = [median(ratios[j : j + 8]) for j in range(0, 32, 8)]
        by_order = [
            median(
                r for r, row in zip(ratios, rows, strict=True) if row["layout"] == name
            )
            for name in ("abba", "baab")
        ]
        x_total, y_total = map(sum, zip(*samples, strict=True))
        unit = 2000 * REPEATS[case]
        absolute = [median(col) / unit for col in zip(*samples, strict=True)]
        dag = median(int(row["dag_ns"]) for row in rows) / unit
        if case == "aa":
            gate = "consistent" if low <= 1 <= high else "unstable"
        elif case in CASES[:4]:
            gate = "faster" if high < 0.90 else "unresolved"
        else:
            gate = (
                "within" if high <= 1.10 else "slower" if low > 1.10 else "unresolved"
            )
        if mid < 1.0 and max(block) >= 1.0 and case != "aa":
            gate += "-unstable"
        stats = [*absolute, mid, low, high, y_total / x_total, max(ratios)]
        counts = [
            ratios.index(max(ratios)),
            sum(r > 1 for r in ratios),
            sum(r >= 1.10 for r in ratios),
        ]
        timing.append(
            "\t".join(
                [
                    panel,
                    case,
                    *[f"{r:.6f}" for r in stats],
                    *map(str, counts),
                    *[f"{r:.6f}" for r in (*by_order, *block, dag)],
                    gate,
                ]
            )
        )

        def total(name, per_sweep=False, batch=rows):
            return sum(
                int(r[name]) * (int(r["sweeps"]) + 1 if per_sweep else 1) for r in batch
            )

        costs = [
            total("observations"),
            total("live"),
            total("sweeps") + 32,
            total("legal", True),
            total("q"),
            total("inspect"),
            total("terms", True),
            total("edges"),
            total("reads"),
            16 * int(rows[0]["states"]) * bool(total("inspect")),
        ]
        work.append("\t".join([panel, case, *map(str, costs)]))
    return {
        name: ("\n".join(lines) + "\n").encode()
        for name, lines in (("timing.tsv", timing), ("work.tsv", work))
    }


def check_lock():
    freeze = read("freeze.json")
    for name, sha in freeze["inputs"].items():
        require(digest((HERE / name).read_bytes()) == sha, f"input mismatch in {name}")
    require(digest(schedule()) == freeze["jobs"], "job schedule")
    return freeze


def review(records, out=None):
    lock = check_lock()
    expected = read("observations.json")
    require(
        {p.name for p in records.iterdir()} == set(expected["files"]),
        "missing or extra archived files",
    )
    for name, sha in expected["files"].items():
        require(
            digest((records / name).read_bytes()) == sha, f"archive mismatch in {name}"
        )
    groups = None
    for arch in ("x86", "arm"):
        data = gzip.decompress((records / f"{arch}.tsv.gz").read_bytes())
        groups, checksum = parse(data)
        runtime = json.loads((records / f"{arch}.json").read_bytes())
        require(
            runtime["arch"] == {"x86": "x86_64", "arm": "aarch64"}[arch]
            and runtime["cpu"] in runtime["allowed"],
            "host or core",
        )
        require(
            runtime["inputs"]
            == {**lock["executables"][arch], "jobs.txt": lock["jobs"]},
            "executables",
        )
        for operation in ("differential", "clock"):
            call = runtime[operation]
            require(
                call["exit"] == 0
                and not call["stderr"]
                and call["wall_ns"] > 0
                and call["user_ns"] > 0,
                "worker failure",
            )
        require(
            runtime["clock"]["stdout"] == digest(data)
            and "4032 differential solves agree" in runtime["tests"],
            "output discrepancy",
        )
        require(checksum == expected["stable"], f"non-clock mismatch on {arch}")
    for name, data in analyze(groups).items():
        if out:
            out.mkdir(parents=True, exist_ok=True)
            (out / name).write_bytes(data)
        else:
            require((HERE / name).read_bytes() == data, f"summary mismatch in {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--records", type=Path)
    group.add_argument("--fresh", type=Path, help="Newly built worker directory")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.records:
        review(args.records, args.out)
    else:
        check_lock()
        subprocess.run([args.fresh / "differential"], check=True)
        data = subprocess.run(
            [args.fresh / "clock"], input=schedule(), stdout=subprocess.PIPE, check=True
        ).stdout
        _, checksum = parse(data)
        require(checksum == read("observations.json")["stable"], "replay differs")
        if args.out:
            with args.out.open("xb") as stream:
                stream.write(gzip.compress(data, mtime=0))
    print("64 groups and 1152 paired records verified")


if __name__ == "__main__":
    main()
