"""Replay non-clock outputs or reconstruct the production screening tables."""

import argparse
import csv
import hashlib
import io
import json
import lzma
import math
import struct
import subprocess
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CASES = [
    "lake",
    "stock",
    "dispatch",
    "loose",
    "cycle",
    "early",
    "ties",
    "outlier",
    "two",
]
ORDERS = ["abdc", "bcad", "cdba", "dacb"]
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
    "legal",
    "terms",
    "sweeps",
    "tolerance",
    "residual",
    "q",
    "edges",
    "inspect",
    "reads",
    "values",
    "actions",
    "times",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((HERE / name).read_bytes())


def jobs():
    salts = read("salts.json")
    keys = read("commitments.json")
    rows = {}
    for panel in "ab":
        salt = salts[panel]
        require(
            len(salt) == 64
            and bytes.fromhex(salt).hex() == salt
            and digest(salt.encode()) == keys[panel],
            "salt",
        )
        for i in range(32):
            tag = f"rivals:v1:{panel}:{salt}:{i}".encode()
            rows[panel, i] = int.from_bytes(hashlib.sha256(tag).digest()[:8], "little")
    require(len(set(rows.values())) == 64, "seed collision")
    return rows


def schedule():
    return "".join(f"{p} {i} {n}\n" for (p, i), n in jobs().items()).encode()


def value(raw):
    x = struct.unpack(">d", bytes.fromhex(raw))[0]
    require(math.isfinite(x), "nonfinite solution")
    return x


def times(row):
    order = row["layout"]
    samples = list(map(int, row["times"].split(",")))
    require(len(samples) == 8 and min(samples) > 0 and order in ORDERS, "clock series")
    by_name = {name: samples[i] + samples[7 - i] for i, name in enumerate(order)}
    a, b, c, d = [by_name[k] for k in "abcd"]
    return ((a + d) / 2, b, c, d / a)


def validate(row):
    case = row["case"]
    width = 24
    live = states = 24
    legal = 576
    if case == "lake":
        states, live, legal, width = 64, 53, 212, 4
    if case == "dispatch":
        states, live, legal, width = 153, 152, 816, 48
    if case in ("cycle", "early"):
        states, live, legal = 2304, 2304, 55296
    if case == "ties":
        states, live, legal, width = 32, 32, 1024, 32
    terms = int(row["terms"])
    visits = int(row["sweeps"]) + 1
    fixed = {"two": 3, "loose": 2, "early": 2, "dispatch": 5, "cycle": 33}
    require(
        case in CASES and 1 < visits <= 1025 and visits == fixed.get(case, visits),
        "passes",
    )
    require(
        int(row["repeats"]) == {"dispatch": 8, "loose": 16, "two": 16}.get(case, 1),
        "repetitions",
    )
    require(
        (int(row["states"]), int(row["legal"])) == (states, legal)
        and legal <= terms <= 3 * legal,
        "shape",
    )
    fitted = case in ("lake", "stock", "loose", "two", "dispatch")
    require(int(row["observations"]) == 16 * legal * fitted, "draw count")
    x = [value(t) for t in row["values"].split(",")]
    actions = row["actions"].split(",")
    require(
        len(x) == len(actions) == states and actions.count("-") == states - live,
        "vectors",
    )
    for i, a in enumerate(actions):
        if a == "-":
            require(x[i] == 0.0, "terminal")
        else:
            require(
                0 <= int(a) < (3 if case == "dispatch" and i >= 8 else width), "choice"
            )
    tol = value(row["tolerance"])
    residual = value(row["residual"])
    require(
        tol == (0.95 * max(map(abs, x)) if case in ("early", "loose") else 1e-12),
        "tolerance",
    )
    require(residual >= 0 and (case in ("cycle", "two") or residual <= tol), "residual")
    require(
        int(row["inspect"]) == legal * (case != "two")
        and int(row["reads"]) == terms * (case != "two"),
        "inspection",
    )
    q, e = int(row["q"]), int(row["edges"])
    require(
        2 * legal + (visits - 2) * live <= q <= visits * legal
        and 2 * terms + (visits - 2) * live <= e <= visits * terms,
        "work",
    )
    require(
        q <= e <= 3 * q and (q == visits * legal) == (e == visits * terms),
        "outcome accounting",
    )
    if case in ("two", "ties"):
        require(q == visits * legal, "dense control")
    times(row)


def parse(data):
    source = csv.DictReader(io.StringIO(data.decode("ascii")), delimiter="\t")
    require(source.fieldnames == HEADER, "header")
    rows = list(source)
    require(
        len(rows) == 64 * len(CASES)
        and all(set(r) == set(HEADER) and None not in r.values() for r in rows),
        "record count",
    )
    groups = {(p, c): [] for p in "ab" for c in CASES}
    for j, ((p, i), seed) in enumerate(jobs().items()):
        batch = rows[j * len(CASES) : (j + 1) * len(CASES)]
        require({r["case"] for r in batch} == set(CASES), "coverage")
        for order, r in enumerate(batch):
            require(
                (
                    r["panel"],
                    int(r["index"]),
                    int(r["seed"]),
                    int(r["order"]),
                    r["layout"],
                )
                == (p, i, seed, order, ORDERS[(i + (p == "b")) % 4]),
                "schedule",
            )
            validate(r)
            groups[p, r["case"]].append(r)
    return groups, digest(
        "".join(
            "\t".join(r[k] for k in HEADER if k != "times") + "\n" for r in rows
        ).encode()
    )


def interval(ratios):
    require(len(ratios) == 32, "incomplete samples")
    ordered = sorted(ratios)
    return ordered[6], median(ordered), ordered[25]


def summary(groups):
    costs = [
        "panel case base_us proposed_us full_us q proposed_q inspection_laws outcomes proposed_outcomes inspected_outcomes calibration_q extra_bytes".replace(
            " ", "\t"
        )
    ]
    timing = [
        "panel case contrast lower median upper worst worst_group slow over10 block0 block1 block2 block3 gate".replace(
            " ", "\t"
        )
    ]
    for (panel, case), rows in groups.items():
        scores = list(map(times, rows))
        absolute = [
            median(col) / (2000 * int(rows[0]["repeats"]))
            for col in list(zip(*scores, strict=True))[:3]
        ]

        def total(key, per_pass=False, records=rows):
            return sum(
                int(r[key]) * (1 + int(r["sweeps"]) if per_pass else 1) for r in records
            )

        work = [
            total("legal", True),
            total("q"),
            total("inspect"),
            total("terms", True),
            total("edges"),
            total("reads"),
            total("legal") * (case in ("loose", "early")),
            16 * int(rows[0]["states"]) * (case != "two"),
        ]
        costs.append(
            "\t".join([panel, case, *[f"{n:.6f}" for n in absolute], *map(str, work)])
        )
        for contrast in ["original", "full", "aa"]:
            ratios = [
                b / a if contrast == "original" else b / c if contrast == "full" else aa
                for a, b, c, aa in scores
            ]
            low, mid, high = interval(ratios)
            blocks = [median(ratios[i : i + 8]) for i in range(0, 32, 8)]
            if contrast == "aa":
                gate = "consistent" if low <= 1 <= high else "unstable"
            elif case in ("lake", "stock", "cycle"):
                gate = (
                    "faster"
                    if high < 0.9
                    else "unresolved"
                    if low <= 1.10
                    else "slower"
                )
            elif contrast == "full":
                gate = "diagnostic"
            else:
                gate = (
                    "within"
                    if high <= 1.10
                    else "slower"
                    if low > 1.10
                    else "unresolved"
                )
            if mid < 1 and max(blocks) >= 1 and contrast != "aa":
                gate += "-unstable"
            counts = [
                ratios.index(max(ratios)),
                sum(x > 1 for x in ratios),
                sum(x >= 1.1 for x in ratios),
            ]
            timing.append(
                "\t".join(
                    [
                        panel,
                        case,
                        contrast,
                        *[f"{n:.6f}" for n in (low, mid, high, max(ratios))],
                        *map(str, counts),
                        *[f"{n:.6f}" for n in blocks],
                        gate,
                    ]
                )
            )
    return {
        name: ("\n".join(table) + "\n").encode()
        for name, table in (("timing.tsv", timing), ("work.tsv", costs))
    }


def check():
    lock = read("freeze.json")
    for name, sha in lock["inputs"].items():
        require(digest((HERE / name).read_bytes()) == sha, f"{name} modified")
    require(digest(schedule()) == lock["jobs"], "jobs modified")
    return lock


def review(records, out=None):
    lock = check()
    manifest = read("observations.json")
    require(
        {p.name for p in records.iterdir()} == set(manifest["files"]),
        "archive incomplete",
    )
    for name, sha in manifest["files"].items():
        require(digest((records / name).read_bytes()) == sha, f"wrong bytes {name}")
    data = lzma.decompress((records / "x86.tsv.xz").read_bytes())
    env = json.loads((records / "x86.json").read_bytes())
    require(
        env["inputs"] == {**lock["executables"], "jobs.txt": lock["jobs"]}
        and env["clock"]["stdout"] == digest(data),
        "runtime integrity",
    )
    require(
        env["arch"] == "x86_64"
        and env["cpu"] in env["allowed"]
        and "4032 differential solves agree" in env["tests"],
        "environment",
    )
    for key in ("clock", "differential"):
        require(
            env[key]["exit"] == 0
            and not env[key]["stderr"]
            and env[key]["wall_ns"] > 0,
            "worker failed",
        )
    groups, checksum = parse(data)
    require(checksum == manifest["stable"], "deterministic digest")
    for name, data in summary(groups).items():
        if out:
            out.mkdir(parents=True, exist_ok=True)
            (out / name).write_bytes(data)
        else:
            require((HERE / name).read_bytes() == data, f"summary mismatch in {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fresh", type=Path)
    source.add_argument("--records", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.records:
        review(args.records, args.out)
    else:
        check()
        subprocess.run([args.fresh / "differential"], check=True)
        result = subprocess.run(
            [args.fresh / "clock"], input=schedule(), stdout=subprocess.PIPE, check=True
        ).stdout
        if args.out:
            with args.out.open("xb") as f:
                f.write(lzma.compress(result))
        require(
            parse(result)[1] == read("observations.json")["stable"],
            "fresh disagreement",
        )
    print("64 groups and 576 paired solves verified")


if __name__ == "__main__":
    main()
