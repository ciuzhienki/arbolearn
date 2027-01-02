"""Rebuild or byte-check the A16 Q workspace snapshots using the standard library."""

import argparse
import csv
import io
import json
import math
from pathlib import Path

from study import ARMS, DOCS, MEMORY, MEMORY_ARMS, STANDARD, certificates, digest

PHASES = [
    "context",
    "model",
    "batches",
    "training",
    "inference",
    "ready",
    "first_fit",
    "first_infer",
    "repeated",
    "verified",
    "retained",
    "drop_session",
    "drop_inference",
    "drop_training",
    "drop_model",
    "cleanup",
]


def counters(sample, free):
    pools = [s["pools"] for s in sample["report"]["streams"]]
    dynamic = [p for stream in pools for p in stream["dynamic"]]
    direct = [stream["dedicated"] for stream in pools]
    all_pools = dynamic + direct + [s["persistent"] for s in pools]
    sliced = [p for p in dynamic if "Sliced" in p["kind"]]
    adaptive = [p for p in dynamic if "Adaptive" in p["kind"]]

    def total(group, key="bytes_reserved"):
        return sum(p["usage"][key] for p in group)

    usage = sample["gpu"]
    for key in ("bytes_in_use", "bytes_padding", "bytes_reserved", "number_allocs"):
        if usage[key] != total(all_pools, key):
            raise ValueError(f"{sample['phase']} device pools disagree on {key}")
    return {
        "live_bytes": usage["bytes_in_use"],
        "padding_bytes": usage["bytes_padding"],
        "reserved_bytes": usage["bytes_reserved"],
        "device_delta_bytes": free - sample["device_free_bytes"],
        "sliced_reserved_bytes": total(sliced),
        "adaptive_reserved_bytes": total(adaptive),
        "adaptive_live_bytes": total(adaptive, "bytes_in_use"),
        "adaptive_largest_bytes": max(
            (p["largest_alloc"] for p in adaptive), default=0
        ),
        "dedicated_reserved_bytes": total(direct),
        "dedicated_live_bytes": total(direct, "bytes_in_use"),
    }


def gap(expected, actual):
    if not expected or not all(
        math.isfinite(v) for row in (expected, actual) for v in row
    ):
        raise ValueError("empty or non-finite model")
    return max(abs(a - b) for a, b in zip(expected, actual, strict=True))


def tables(folder):
    summary, stages = [], []
    hashes = certificates(folder, MEMORY_ARMS)
    for case, changes in MEMORY.items():
        data = {
            v: json.loads((folder / f"mem-{case}" / f"{v}.json").read_bytes())
            for v in MEMORY_ARMS
        }
        spec = STANDARD | changes
        expected = data["baseline"]["weights"]
        for variant, result in data.items():
            samples = result["samples"]
            if spec != result["spec"] or [s["phase"] for s in samples] != PHASES:
                raise ValueError(f"{case}/{variant} spec or phase mismatch")
            if len({s["device_total_bytes"] for s in samples}) != 1:
                raise ValueError("device capacity changed")
            free = samples[0]["device_free_bytes"]
            snapshots = {s["phase"]: counters(s, free) for s in samples}
            key = {"case": case, "variant": ARMS[variant]}
            for phase, row in snapshots.items():
                stages.append(key | {"phase": phase} | row)
            row = key | {
                "spec": json.dumps(spec, sort_keys=True, separators=(",", ":")),
                "context_free_bytes": free,
                "input_sha256": digest(folder / f"mem-{case}" / f"{variant}.json"),
                "executable_sha256": hashes["q-" + variant],
            }
            for phase in ("repeated", "retained"):
                for metric in ("live_bytes", "reserved_bytes", "device_delta_bytes"):
                    row[f"{phase}_{metric}"] = snapshots[phase][metric]
            for target in ("online", "target"):
                row[f"max_abs_{target}"] = gap(
                    expected[target], result["weights"][target]
                )
            summary.append(row)
    return {"summary.csv": summary, "stages.csv": stages}


def publish(outputs, write, dest):
    if write:
        dest.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        body = output.getvalue().encode()
        path = dest / name
        if path.is_symlink():
            raise ValueError(f"refusing symlink {path}")
        if write:
            path.write_bytes(body)
        elif path.read_bytes() != body:
            raise ValueError(f"{name} differs")
        print(name, len(rows), "rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="directory containing mem-*/{variant}.json"
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--dest", type=Path, default=DOCS)
    args = parser.parse_args()
    publish(tables(args.folder), args.write, args.dest)


if __name__ == "__main__":
    main()
