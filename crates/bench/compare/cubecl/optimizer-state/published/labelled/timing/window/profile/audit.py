"""Check six interval-seven Nsight exports and their paired training reports."""

import argparse
import gzip
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[6] / "training")]
from control_profile_trace import summarize_trace
from review import CASES, STEPS, finite, pack, require, sha, sizes, table

ARCHIVE = HERE / "captures.json.gz"
MODES = ("once", "window")


def training(path, case, mode):
    r = json.loads(path.read_bytes())
    require(
        (r["case"], r["mode"], r["shape"], r["seed"], r["rate"])
        == (case, mode, CASES[case], 8015, 0.004),
        "wrong workload",
    )
    require(all(x >= 0 for x in r["losses"]), "negative loss")
    proof = {"losses": sha(pack(r["losses"], STEPS[-1]))}
    for step, row in zip(STEPS, r["checks"], strict=True):
        require(
            row["step"] == step
            and row["clock"] == (step if step != STEPS[-1] else None)
            and finite(row["quality"]),
            "wrong snapshot",
        )
        proof[str(step)] = {
            "quality": row["quality"],
            **{k: sha(pack(row[k], n)) for k, n in sizes(case).items()},
        }
    return proof


def trace(path):
    s = summarize_trace(path)
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        require(
            db.execute("SELECT name FROM TARGET_INFO_GPU").fetchall()
            == [("NVIDIA A16",)],
            "wrong GPU",
        )
        require(
            db.execute(
                "SELECT max(start) FROM CUDA_GPU_MEMORY_USAGE_EVENTS"
            ).fetchone()[0]
            < 0,
            "unexpected memory activity",
        )
        require(
            not db.execute(
                """SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName=s.id
               WHERE coalesce(k.graphNodeId,0)=0 AND coalesce(s.value,'') NOT GLOB 'refresh_kernel_*'"""
            ).fetchone(),
            "unexpected direct kernel",
        )
        # This exporter puts driver symbols in its runtime table.
        [(start, stop)] = db.execute(
            """SELECT max(CASE WHEN value='cuProfilerStart' THEN end END),
                      min(CASE WHEN value='cuProfilerStop' THEN start END)
               FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON nameId=id"""
        )
        for kind in ("KERNEL", "MEMCPY"):
            [(first, last)] = db.execute(
                f"SELECT min(start),max(end) FROM CUPTI_ACTIVITY_KIND_{kind}"
            )
            require(start <= first <= last <= stop, "activity outside capture")
        for kind, first, last in db.execute(
            "SELECT syncType,start,end FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"
        ):
            require(
                first > stop if kind == 4 else start <= first <= last <= stop,
                "misplaced wait",
            )
    return {
        "sqlite": sha(path.read_bytes()),
        "api": {k: v["calls"] for k, v in s["api"].items()},
        "sync": {k: v["calls"] for k, v in s["synchronization"].items()},
        "copies": {k: [v["calls"], v["bytes"]] for k, v in s["transfers"].items()},
        "graphs": s["graph_nodes"]["kernel"],
        "kernels": s["kernels"]["calls"],
        "driver": [s["api_groups"][k]["calls"] for k in ("allocate", "module")],
        "busy": s["gpu_busy_ms"],
        "idle": s["gpu_idle"]["total_ms"],
        "span": s["gpu_span_ms"],
    }


def collect(root):
    data = {k: (root / k).read_text().strip() for k in ("version", "worker")}
    for case in CASES:
        data[case] = {}
        for mode in MODES:
            base = root / f"{case}-{mode}"
            data[case][mode] = {
                "proof": training(base.with_suffix(".json"), case, mode),
                **trace(base.with_suffix(".sqlite")),
            }
    return data


def rows(data):
    require(re.fullmatch("[0-9a-f]{64}", data["worker"]), "bad worker hash")
    for case in CASES:
        pair = data[case]
        n = 105 if case == "soft-tiny" else 137
        require(pair["once"]["proof"] == pair["window"]["proof"], f"{case} diverged")
        for mode in MODES:
            r = pair[mode]
            a = r["api"]
            direct, waits, switches = (16, 5, 77) if mode == "once" else (10, 2, 32)
            require(
                r["copies"] == {"htod": [4, 512], "dtoh": [4, 128]}
                and r["driver"] == [0, 0]
                and r["sync"] == {"event": waits, "context": 1}
                and a["cuEventSynchronize"] == waits
                and a["cuCtxSynchronize"] == 1
                and a["cuProfilerStart"] == a["cuProfilerStop"] == 1
                and a["cuCtxSetCurrent"] == switches
                and a["cuGraphLaunch"] == 4
                and a["cuLaunchKernel"] == direct
                and r["graphs"] == {"calls": 4 * n, "distinct_ids": n}
                and r["kernels"] == direct + 4 * n
                and abs(r["span"] - r["busy"] - r["idle"]) < 1e-8,
                f"unexpected trace for {case} {mode}",
            )
            yield [
                case,
                mode,
                r["kernels"],
                4 * n,
                direct,
                waits,
                f"{r['busy']:.3f}",
                f"{r['idle']:.3f}",
            ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--create", action="store_true")
    cli.add_argument("--readme", action="store_true")
    args = cli.parse_args()
    if args.raw:
        data = collect(args.raw)
        raw = json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    else:
        raw = gzip.decompress(ARCHIVE.read_bytes())
        data = json.loads(raw)
    text = "\n".join(
        table(
            "Case,Mode,Kernels,In Graph,Refresh,Event Waits,Milliseconds Busy,Milliseconds Idle",
            rows(data),
        )
    )
    if args.create:
        require(args.raw, "need raw inputs")
        with ARCHIVE.open("xb") as out:
            out.write(gzip.compress(raw, mtime=0))
    if args.readme:
        doc = (HERE / "README.md").read_text()
        require(text in doc and sha(raw) in doc, "stale profile")
    print(text, sha(raw), sep="\n")


if __name__ == "__main__":
    main()
