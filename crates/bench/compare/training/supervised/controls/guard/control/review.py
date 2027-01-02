"""Pack and replay the A16 DQN comparison without dropping the network weights."""

import argparse
import gzip
import json
import lzma
import struct
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from controls.guard.control import qa_rolling as qa
from controls.guard.control.qa_rolling import ARMS, encoded, require
from controls.review import sha, table

ARCHIVE = HERE / "runs.jsonl.xz"
CONTROLLER = "6e64fa3834d34d04490c9bed121e8cdade762b5209132d3193602d2f0f6be6ee"


def source(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    lines = [encoded(meta)]
    for i, digest in enumerate(meta["trials"]):
        raw = gzip.decompress((folder / f"{i:03}.json.gz").read_bytes())
        require(sha(raw) == digest, f"changed report {i}")
        row = json.loads(raw)
        for side in ARMS:
            weights = row[side]["weights"]
            for key, values in weights.items():
                weights[key] = qa.bits(values).hex()
        lines.append(encoded(row))
    return b"\n".join(lines) + b"\n"


def unpack(row):
    # Each exported f32 parameter widens to f64. Return the complete JSON record for hashing.
    for side in ARMS:
        weights = row[side]["weights"]
        for key, bits in weights.items():
            weights[key] = [x for (x,) in struct.iter_unpack("<f", bytes.fromhex(bits))]
    return row


def restore(data):
    meta, *rows = map(json.loads, data.splitlines())
    require(
        meta["controller"] == CONTROLLER == sha(Path(qa.__file__).read_bytes())
        and meta["seeds"] == 6
        and meta["count"] == qa.COUNT
        and meta["warmup"] == qa.WARM
        and meta["gpu"].startswith("NVIDIA A16,")
        and set(meta["binaries"]) == set(ARMS)
        and len(set(meta["binaries"].values())) == 2,
        "unexpected protocol or workers",
    )
    groups = {case: [] for case in qa.CASES}
    observed = {}
    builds = set()
    for row, digest, (spec, order) in zip(
        rows, meta["trials"], qa.panel(meta["seeds"]), strict=True
    ):
        require((row["spec"], row["order"]) == (spec, order), "unexpected trial")
        require(qa.digest(unpack(row)) == digest, "different reconstructed trial")
        issues = qa.check(row)
        require(not issues, f"{spec}: {issues}")
        fixture = row["reference"]["fixture"]
        builds.add(qa.digest(fixture["build"]))
        key = spec["task"], spec["seed"]
        require(
            observed.setdefault(key, fixture) == fixture,
            "different replay across methods",
        )
        groups[spec["task"], spec["method"]].append(row)
    require(len(builds) == 1, "different builds")
    return groups


def both(values, fmt):
    return " / ".join(format(x, fmt) if x is not None else "missing" for x in values)


def labelled(groups):
    for (task, method), rows in groups.items():
        yield (task, "DQN" if method == "dqn" else "Double DQN"), rows


def tails(groups):
    for case, rows in labelled(groups):
        ratios = []
        for first in ARMS:
            sub = [r for r in rows if r["order"][0] == first]
            require(len(sub) == 3, "unbalanced worker order")
            ratios.append(f"{qa.summarize(sub)['p95']['paired']:.4f}")
        slower = []
        for row in rows:
            a, b = [qa.p95(row[k]["fit"]["times_ns"]) for k in ARMS]
            if b > a:
                slower.append(f"{row['spec']['seed']} ({b / a:.4f})")
        yield [*case, *ratios, ", ".join(slower) or "none"]


def tables(groups):
    speed, cost, scores = [], [], []
    for case, rows in labelled(groups):
        summary = qa.summarize(rows)
        a, b = summary["p50"], summary["p95"]
        speed.append(
            [
                *case,
                both(a["ms"], ".3f"),
                both(b["ms"], ".3f"),
                both(summary["rows_s"], ",d"),
                both([a["paired"], b["paired"]], ".4f"),
                both([a["lower"], b["lower"]], "d"),
            ]
        )
        first = [median(r[k]["warm"]["times_ns"][0] for r in rows) / 1e6 for k in ARMS]
        cost.append(
            [
                *case,
                both(summary["setup_ms"], ".2f"),
                both(first, ".3f"),
                both(summary["peak_rss_mib"], ".2f"),
                both(summary["reserved_mib"], ".2f"),
            ]
        )
        quality = summary["quality"]
        starts = [r["reference"]["quality"]["start"] for r in rows]
        scores.append(
            [
                *case,
                len(rows),
                f"{quality['start']:.7f}",
                f"{min(starts):.7f} to {max(starts):.7f}",
                f"{quality['mean']:.7f}",
                f"{quality['q_rmse']:.7f}",
            ]
        )
    yield from table(
        "Task,Method,P50,P95,Rows per Second,Paired Ratios,Lower Counts", speed
    )
    yield ""
    yield from table(
        "Task,Method,Reference First,Candidate First,Slower Seed and Ratio",
        tails(groups),
    )
    yield ""
    yield from table("Task,Method,Setup,First Fit,Peak RSS,Reserved", cost)
    yield ""
    yield from table("Task,Method,Matched,Start,Start Range,Mean,Q RMSE", scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="read the original controller output")
    cli.add_argument("--create", action="store_true", help="write a missing archive")
    cli.add_argument(
        "--readme", action="store_true", help="check tables when reading raw output"
    )
    args = cli.parse_args()
    if args.create and not args.raw:
        cli.error("--create needs --raw")
    data = source(args.raw) if args.raw else lzma.decompress(ARCHIVE.read_bytes())
    output = "\n".join(tables(restore(data)))
    if not args.raw or args.readme:
        text = (HERE / "README.md").read_text()
        require(
            sha(data) in text and all(s in text for s in output.split("\n\n")),
            "different archive or tables",
        )
    if args.raw and (args.create or args.readme) and ARCHIVE.exists():
        require(data == lzma.decompress(ARCHIVE.read_bytes()), "different raw results")
    elif args.create:
        packed = lzma.compress(data, preset=3)
        require(len(packed) < 2**20, f"archive size {len(packed)} bytes")
        with ARCHIVE.open("xb") as f:
            f.write(packed)
    print(sha(data))
    print(output)
