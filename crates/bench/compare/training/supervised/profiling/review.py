"""Check the A16 capture summaries and reproduce the tables without a GPU."""

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "archive"), str(HERE.parents[1])]

from _audit import finite, outside, require
from control_profile_trace import API_GROUPS

SHAPES = {
    "ce-odd": [17, 12, 31, 3],
    "mse-wide": [128, 32, 128, 8],
    "soft-tiny": [1, 12, 7, 3],
}
MODES = ("eager", "gradient", "sequence", "jax")
WORKERS = {
    "ml4",
    "capture.py",
    "_fixture.py",
    "jax_peer.py",
    "panel.py",
    "_review.py",
    "test_panel.py",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(root):
    version = (root / "nsys.txt").read_bytes()
    manifest = (root / "workers").read_bytes()
    workers = {}
    for line in manifest.decode().splitlines():
        digest, path = line.split()
        name = Path(path).name
        require(name in WORKERS and name not in workers, "unexpected worker")
        workers[name] = digest
    reports = {key: (root / key / "profile.json").read_bytes() for key in SHAPES}
    meta = {
        "nsys": version.decode().strip(),
        "workers": workers,
        "sha256": {
            "nsys.txt": sha(version),
            "workers": sha(manifest),
            **{key: sha(data) for key, data in reports.items()},
        },
    }
    return (json.dumps(meta, separators=(",", ":")) + "\n").encode() + b"".join(
        reports.values()
    )


def check_numerics(report):
    checks = report["checks"]
    require(report["matched"] is True and tuple(checks) == MODES[:-1], "missing match")
    # The three comparisons retained identical losses, quality, and gap summaries.
    row = checks["eager"]
    require(all(r == row for r in checks.values()), "Rust comparisons differ")
    require(row["close"] is True and row["first_loss_ok"] is True, "failed short check")
    if report["spec"]["objective"] != "mse":
        require(row["disagreements"] == 0, "different predicted labels")
    x, y = row["rust"]["losses"], row["jax"]["losses"]
    require(
        len(x) == len(y) == 33 and all(finite(v) and v >= 0 for v in x + y),
        "bad loss trace",
    )
    require(not any(map(outside, x, y)), "loss outside f32 tolerance")
    gap = row["gap"]
    peak = max(abs(a - b) for a, b in zip(x, y, strict=True))
    require(peak == gap["losses"]["max_abs"], "loss maximum differs")
    for name in ("losses", "params", "scores"):
        value = gap[name]["max_abs"]
        require(gap[name]["first"] is None and finite(value) and value >= 0, "bad gap")


def ns(row):
    return round(row["total_ms"] * 1_000_000)


def totals(row, parts):
    require(
        row["calls"] == sum(p["calls"] for p in parts)
        and ns(row) == sum(map(ns, parts)),
        "inconsistent activity totals",
    )


def kernel_count(activity, prefix):
    return sum(
        row["calls"]
        for k, row in activity["kernel_breakdown"].items()
        if k.startswith(prefix)
    )


def check_activity(mode, activity):
    api = activity["api"]
    groups = activity["api_groups"]
    # Use the same first matching expression as the SQLite reader.
    members = {key: [] for key in (*API_GROUPS, "other")}
    for name, row in api.items():
        group = next(
            (k for k, pat in API_GROUPS.items() if re.search(pat, name)), "other"
        )
        members[group].append(row)
    require(groups.keys() == members.keys(), "different API groups")
    for key, rows in members.items():
        totals(groups[key], rows)
    require(
        api["cuProfilerStart"]["calls"] == api["cuProfilerStop"]["calls"] == 1,
        "wrong range",
    )
    require(
        groups["allocate"]["calls"] == groups["module"]["calls"] == 0, "unexpected API"
    )
    launches = sum(
        row["calls"]
        for k, row in api.items()
        if re.fullmatch(r"(?:cu|cuda)GraphLaunch(?:_ptsz)?(?:_v\d+)?", k)
    )
    expected = {"eager": 0, "gradient": 32, "sequence": 4, "jax": 33}
    require(
        launches == activity["graph_launches"] == expected[mode], "wrong graph count"
    )
    kernels = activity["kernels"]
    totals(kernels, activity["kernel_breakdown"].values())
    nodes = activity["graph_nodes"]
    require(
        kernels["calls"] - nodes["kernel"]["calls"]
        == groups["launch"]["calls"] - launches,
        "unaccounted kernel events",
    )
    copies = activity["transfers"]
    require(
        copies.keys() == ({"dtoh", "dtod"} if mode == "jax" else {"dtoh"}),
        "unexpected copy",
    )
    require(
        copies["dtoh"]["bytes"] == 128
        and copies["dtoh"]["calls"] == groups["copy"]["calls"]
        and nodes["memcpy"]["calls"] == copies.get("dtod", {}).get("calls", 0),
        "different transfer totals",
    )
    sync = {k: r["calls"] for k, r in activity["synchronization"].items()}
    expected_sync = {
        "context": 1,
        **({"stream_wait_event": 3} if mode == "jax" else {"event": 2}),
    }
    require(
        sync == expected_sync and sum(sync.values()) == groups["synchronize"]["calls"],
        "wrong waits",
    )
    require(
        round(activity["gpu_span_ms"] * 1e6)
        == round(activity["gpu_busy_ms"] * 1e6) + ns(activity["gpu_idle"]),
        "inconsistent GPU coverage",
    )
    device = activity["driver_memory"]["device"]
    require(
        device["complete"] is True
        and device["initial_bytes"] == device["freed_bytes"] == 0
        and device["allocated_bytes"]
        == device["peak_bytes"]
        == device["final_bytes"]
        > 0,
        "incomplete driver accounting",
    )


def check(data):
    lines = data.splitlines(keepends=True)
    meta = json.loads(lines[0])
    require(
        meta.keys() == {"nsys", "workers", "sha256"}
        and meta["nsys"] == "NVIDIA Nsight Systems version 2026.5.2.448-265239295993v0"
        and sha((meta["nsys"] + "\n").encode()) == meta["sha256"]["nsys.txt"],
        "wrong profiler",
    )
    # Only the profiler version contains a sequence of dotted numbers.
    require(
        not re.search(rb"[/@\\]|(?:\d+\.){3}\d+\b", data[len(lines[0]) :]),
        "path or address",
    )
    workers, hashes = meta["workers"], meta["sha256"]
    require(
        workers.keys() == WORKERS and hashes.keys() == {"nsys.txt", "workers", *SHAPES},
        "wrong inputs",
    )
    require(
        all(
            re.fullmatch(r"[a-f0-9]{64}", h)
            for h in (*workers.values(), *hashes.values())
        ),
        "bad digest",
    )
    reports = {}
    for case, line in zip(SHAPES, lines[1:], strict=True):
        require(sha(line) == hashes[case], "profile hash differs")
        report = json.loads(line)
        reports[case] = report
        first = next(iter(reports.values()))
        cfg = report["execution"]
        require(
            cfg == first["execution"]
            and cfg["program_sha256"] == workers["ml4"]
            and cfg["supervised_jax_sha256"] == workers["jax_peer.py"]
            and cfg["accelerator"] == ["NVIDIA A16, 580.178.04"]
            and cfg["workers"] == 2
            and cfg["affinity"] == [0, 1],
            "different execution",
        )
        spec = {
            "shape": SHAPES[case],
            "objective": case.split("-")[0],
            "rate": 0.004,
            "seed": 41,
            "group": True,
        }
        require(
            report["spec"] == spec and report["updates"] == 32 and report["width"] == 8,
            "wrong case",
        )
        captures = report["captures"]
        require(tuple(captures) == MODES, "incomplete capture")
        build = first["captures"]["eager"]["metadata"]
        flags = (
            "checked_gradients",
            "profile_rolling",
            "eager_cuda",
            "cube_adam",
            "cube_blas",
            "row_losses",
        )
        require(
            all(build[k] is True for k in flags) and build["debug_assertions"] is False,
            "wrong build",
        )
        for mode, capture in captures.items():
            info = capture["metadata"]
            if mode == "jax":
                require(
                    info["fixture"] == report["fixture"]
                    and re.fullmatch("[0-9a-f]{64}", report["fixture"])
                    and info["boundary"] == "group"
                    and info["device"] == "NVIDIA A16"
                    and info["jax"] == "0.12.2"
                    and info["backend"] == "gpu"
                    and info["precision"] == "highest"
                    and info["x64"] is info["powi"] is False
                    and info["jit"] is info["checked_gradients"] is True,
                    "different JAX configuration",
                )
            else:
                require(info == build, "different Burn build")
            check_activity(mode, capture["activity"])
        check_numerics(report)
    return reports


def table(header, rows):
    yield "| " + " | ".join(header.split(",")) + " |"
    yield "| --- |" + " ---: |" * header.count(",")
    for row in rows:
        yield "| " + " | ".join(map(str, row)) + " |"


def tables(reports):
    activity, common, gaps, symbols = [], {}, [], []
    for case, report in reports.items():
        for mode, capture in report["captures"].items():
            label = "JAX" if mode == "jax" else mode
            a = capture["activity"]
            groups = a["api_groups"]
            graph = a["graph_launches"]
            device_copy = a["transfers"].get("dtod", {"calls": 0, "bytes": 0})
            activity.append(
                (
                    case,
                    label,
                    groups["launch"]["calls"] - graph,
                    graph,
                    a["graph_nodes"]["kernel"]["calls"],
                    a["kernels"]["calls"],
                    f"{device_copy['calls']} / {device_copy['bytes']}",
                    f"{a['gpu_busy_ms']:.3f}",
                    f"{a['gpu_idle']['total_ms']:.3f}",
                    f"{a['driver_memory']['device']['peak_bytes'] / 2**20:.3f}",
                )
            )
            row = (
                label,
                groups["synchronize"]["calls"],
                groups["host_callback"]["calls"],
                a["transfers"]["dtoh"]["calls"],
                kernel_count(a, "refresh_kernel_"),
                kernel_count(a, "step_kernel_"),
            )
            require(
                common.setdefault(mode, row) == row, "different counts across cases"
            )
        check = report["checks"]["eager"]
        gaps.append(
            (
                case,
                *(
                    f"{check['gap'][key]['max_abs']:.6g}"
                    for key in ("losses", "params", "scores")
                ),
                check.get("disagreements", "-"),
            )
        )
        if case != "soft-tiny":
            cells = [case]
            for mode, prefix in (
                ("sequence", "ampere_sgemm"),
                ("jax", "gemm_fusion"),
                ("sequence", "reduce_kernel"),
                ("sequence", "refresh_kernel"),
            ):
                a = report["captures"][mode]["activity"]
                total = sum(
                    ns(v)
                    for k, v in a["kernel_breakdown"].items()
                    if k.startswith(prefix)
                )
                cells.append(f"{kernel_count(a, prefix)} / {total / 1e6:.3f}")
            symbols.append(cells)
    yield from table(
        "Case,Mode,Direct,Graphs,Graph Kernels,All Kernels,D2D Copies / Bytes,Busy,Gaps,Device MiB",
        activity,
    )
    yield ""
    yield from table(
        "Mode,Sync APIs,Host Functions,D2H Copies,Refresh Kernels,Step Kernels",
        common.values(),
    )
    yield ""
    yield from table(
        "Case,Sequence SGEMM,JAX GEMM Fusion,Sequence Reduction,Sequence Refresh",
        symbols,
    )
    yield ""
    yield from table("Case,Loss Gap,Parameter Gap,Score Gap,Changed Labels", gaps)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--raw", type=Path, help="verify the original reports and input hashes"
    )
    cli.add_argument(
        "--create", action="store_true", help="build a missing archive from --raw"
    )
    args = cli.parse_args()
    path = HERE / "profiles.jsonl.gz"
    if args.create and not args.raw:
        cli.error("--create requires --raw")
    data = source(args.raw) if args.create else gzip.decompress(path.read_bytes())
    if args.raw and not args.create:
        require(data == source(args.raw), "original reports differ")
    rendered = "\n".join(tables(check(data)))
    doc = (HERE / "README.md").read_text()
    require(sha(data) in doc, "different archive digest")
    require(all(block in doc for block in rendered.split("\n\n")), "stale tables")
    if args.create:
        with path.open("xb") as out:
            out.write(gzip.compress(data, compresslevel=9, mtime=0))
    print(sha(data))
    print(rendered)


if __name__ == "__main__":
    main()
