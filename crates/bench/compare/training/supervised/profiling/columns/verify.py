"""Audit A16 replay layouts from capture.py summaries, node traces, or an archive."""

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from itertools import groupby, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]

from control_profile_trace import API_GROUPS, distribution, summarize_trace
from review import (
    MODES,
    SHAPES,
    check_activity,
    check_numerics,
    ns,
    require,
    sha,
    table,
    totals,
)

LAYOUTS = {"plain8": (8, False), "columns8": (8, True), "bound32": (32, False)}
REFRESH = "refresh_kernel_"


def expected(width, columns):
    # Schedule, four weight or bias tensors, and two moments per tensor.
    # One group binds immutable examples before the measured range.
    fields = 0 if width == 32 else 2 if columns else 2 * width
    return [(13 + fields + (i > 0) + 7) // 8 for i in range(32 // width)]


def trace(path, activity):
    """Keep kernel order and durations without exporting timestamps or node IDs."""
    summary = summarize_trace(path)
    require(
        summary == {k: v for k, v in activity.items() if k != "graph_launches"},
        "SQLite differs from the summary",
    )
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        events = db.execute(
            "SELECT graphNodeId, value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "LEFT JOIN StringIds s ON k.shortName=s.id ORDER BY k.start"
        )
        runs = [
            (flag, list(rows)) for flag, rows in groupby(events, lambda r: bool(r[0]))
        ]
    groups = []
    for direct, graph in zip(runs[::2], runs[1::2], strict=True):
        require(not direct[0] and graph[0], "expected refreshes before each graph")
        require(
            all(0 <= a <= b for run in (direct, graph) for _, _, a, b in run[1]),
            "invalid kernel interval",
        )
        groups.append(
            {
                "refresh": [[name, b - a] for _, name, a, b in direct[1]],
                "nodes": len(graph[1]),
                "distinct": len({r[0] for r in graph[1]}),
                "graph_ns": sum(b - a for _, _, a, b in graph[1]),
            }
        )
    return groups


def traversal(groups, activity, counts):
    nodes = activity["graph_nodes"]["kernel"]["distinct_ids"]
    direct = defaultdict(list)
    graph_ns = 0
    for count, group in zip(counts, groups, strict=True):
        require(
            group.keys() == {"refresh", "nodes", "distinct", "graph_ns"}
            and len(group["refresh"]) == count
            and group["nodes"] == group["distinct"] == nodes > 0
            and type(group["graph_ns"]) is int
            and group["graph_ns"] > 0,
            "different refresh or graph sequence",
        )
        graph_ns += group["graph_ns"]
        for name, duration in group["refresh"]:
            require(
                name.startswith(REFRESH) and type(duration) is int and duration >= 0,
                "invalid direct kernel",
            )
            direct[name].append(duration)
    symbols = {
        k: v for k, v in activity["kernel_breakdown"].items() if k.startswith(REFRESH)
    }
    require(
        {k: distribution(v) for k, v in direct.items()} == symbols
        and graph_ns + sum(map(ns, symbols.values())) == ns(activity["kernels"]),
        "kernel order record disagrees with summary",
    )


def counts(activity):
    api = activity["api"]
    groups = activity["api_groups"]
    members = {group: [] for group in (*API_GROUPS, "other")}
    for name, row in api.items():
        key = next(
            (k for k, pat in API_GROUPS.items() if re.search(pat, name)), "other"
        )
        members[key].append(row)
    require(groups.keys() == members.keys(), "different API groups")
    for group, rows in members.items():
        totals(groups[group], rows)
    calls = {k: v["calls"] for k, v in groups.items()}
    require(
        api["cuProfilerStart"]["calls"] == api["cuProfilerStop"]["calls"] == 1,
        "wrong range",
    )
    require(api["cuGraphLaunch"]["calls"] == activity["graph_launches"], "graph total")
    totals(activity["kernels"], activity["kernel_breakdown"].values())
    return calls


def audit(report, layout, case, groups):
    width, columns = LAYOUTS[layout]
    spec = {
        "objective": case.split("-")[0],
        "shape": SHAPES[case],
        "seed": 41,
        "group": True,
        "rate": 0.004,
    }
    require(
        report["spec"] == spec and report["width"] == width and report["updates"] == 32,
        "wrong case or width",
    )
    captures = report["captures"]
    require(tuple(captures) == MODES, "missing control")
    sequence = captures["sequence"]
    build = sequence["metadata"]
    eager = captures["eager"]["metadata"]
    require(
        build.get("packed_columns", False) is columns
        and eager.get("packed_columns", False) is False
        and (build | {"packed_columns": False}) == (eager | {"packed_columns": False})
        and captures["gradient"]["metadata"] == eager
        and eager["debug_assertions"] is False
        and all(
            eager[k] is True
            for k in (
                "cube_blas",
                "cube_adam",
                "profile_rolling",
                "checked_gradients",
                "row_losses",
                "eager_cuda",
            )
        ),
        "different Burn mode or build",
    )
    jax = captures["jax"]["metadata"]
    require(
        jax["fixture"] == report["fixture"]
        and re.fullmatch("[0-9a-f]{64}", report["fixture"])
        and jax["backend"] == "gpu"
        and jax["boundary"] == "group"
        and jax["precision"] == "highest"
        and jax["powi"] is jax["x64"] is False
        and jax["device"] == "NVIDIA A16"
        and jax["jit"] is jax["checked_gradients"] is True,
        "different JAX control",
    )
    check_numerics(report)
    for mode in ("eager", "gradient", "jax"):
        check_activity(mode, captures[mode]["activity"])
    a = sequence["activity"]
    calls = counts(a)
    device = a["driver_memory"]["device"]
    require(
        device["complete"] is True
        and device["peak_bytes"] > 0
        and round(a["gpu_span_ms"] * 1e6)
        == round(a["gpu_busy_ms"] * 1e6) + ns(a["gpu_idle"]),
        "unverified sequence memory or coverage",
    )
    refresh = {
        k: v["calls"] for k, v in a["kernel_breakdown"].items() if k.startswith(REFRESH)
    }
    per_group = expected(width, columns)
    launches = len(per_group)
    direct = sum(refresh.values())
    nodes = a["graph_nodes"]["kernel"]
    require(
        a["graph_launches"] == launches
        and nodes["calls"] == nodes["distinct_ids"] * launches
        and direct
        == sum(per_group)
        == a["kernels"]["calls"] - nodes["calls"]
        == calls["launch"] - launches
        == a["api"]["cuLaunchKernel"]["calls"],
        "unexpected refresh, graph or total launches",
    )
    copies = a["transfers"]
    waits = {k: v["calls"] for k, v in a["synchronization"].items()}
    require(
        set(copies) == {"dtoh"}
        and copies["dtoh"]["calls"] == launches == calls["copy"]
        and copies["dtoh"]["bytes"] == 128
        and waits == {"context": 1, "event": 2}
        and calls["synchronize"] == sum(waits.values()),
        "different transfers or waits",
    )
    require(
        not any(calls[k] for k in ("allocate", "module", "host_callback"))
        and not any(
            re.search("Capture|Instantiate|Compile|Link|GraphCreate", k)
            for k in a["api"]
        ),
        "unexpected allocation, module, graph setup or callback API",
    )
    if groups is not None:
        traversal(groups, a, per_group)
    row = (
        case,
        layout,
        launches,
        direct,
        nodes["calls"],
        calls["copy"],
        calls["synchronize"],
        " + ".join(str(len(g["refresh"])) for g in groups) if groups else "-",
    )
    return row, refresh


PAIRS = tuple(product(SHAPES, LAYOUTS))
DIGEST = r"[a-f0-9]{64}"


def source(root, *, strict=True, pairs=PAIRS):
    """Archive exact JSON lines and just the checked traversal of each SQLite file."""
    meta = {"runs": []}
    manifest, version = root / "workers", root / "nsys.txt"
    if strict or (manifest.is_file() and version.is_file()):
        workers = {}
        raw = manifest.read_bytes()
        for line in raw.decode().splitlines():
            digest, path = line.split(maxsplit=1)
            name = Path(path).name
            require(name not in workers, "duplicate worker")
            workers[name] = digest
        nsys = version.read_bytes()
        meta.update(
            workers=workers,
            nsys=nsys.decode().strip(),
            sha256={"workers": sha(raw), "nsys.txt": sha(nsys)},
        )
    lines = []
    for case, layout in pairs:
        folder = root / case / layout
        status = folder.with_suffix(".exit")
        row = {"case": case, "layout": layout}
        if strict or status.exists():
            require(status.read_bytes() == b"0\n", f"{case} {layout} failed")
            row["exit"] = 0
        line = (folder / "profile.json").read_bytes()
        row["profile"] = sha(line)
        path = folder / "sequence.sqlite"
        if strict or path.is_file():
            require(path.is_file(), f"{case} {layout} is missing its node trace")
            activity = json.loads(line)["captures"]["sequence"]["activity"]
            row["groups"] = trace(path, activity)
            with path.open("rb") as file:
                row["sqlite"] = hashlib.file_digest(file, "sha256").hexdigest()
        meta["runs"].append(row)
        lines.append(line)
    return (json.dumps(meta, separators=(",", ":")) + "\n").encode() + b"".join(lines)


def provenance(meta, config):
    workers, hashes = meta["workers"], meta["sha256"]
    require(
        meta.keys() == {"workers", "nsys", "sha256", "runs"}
        and re.fullmatch(r"NVIDIA Nsight Systems version [0-9.]+-\d+v\d+", meta["nsys"])
        and hashes.keys() == {"workers", "nsys.txt"}
        and sha((meta["nsys"] + "\n").encode()) == hashes["nsys.txt"]
        and {
            "supervised",
            "jax_peer.py",
            "capture.py",
            "_fixture.py",
            "_review.py",
            "panel.py",
        }
        <= workers.keys()
        and all(
            re.fullmatch(r"\w+\.py", key) for key in workers.keys() - {"supervised"}
        )
        and all(re.fullmatch(DIGEST, h) for h in (*hashes.values(), *workers.values())),
        "bad manifest or profiler version",
    )
    digest = workers["supervised"]
    require(
        config.keys()
        == {
            "workers",
            "affinity",
            "machine",
            "program_sha256",
            "jax_worker_sha256",
            "cubecl_environments",
            "supervised_jax_sha256",
            "accelerator",
        }
        and config["program_sha256"] == digest
        and config["supervised_jax_sha256"] == workers["jax_peer.py"]
        and config["cubecl_environments"] == {"rust": "q-control-" + digest[:16]},
        "different binary, tuning environment, or JAX script",
    )


def check(data, *, strict=True, pairs=PAIRS):
    head, *lines = data.splitlines(keepends=True)
    meta = json.loads(head)
    require(
        not re.search(rb"[/@\\]|(?:\d+\.){3}\d+\b", b"".join(lines))
        and not re.search(rb"[/@\\]", head),
        "unexpected path or address",
    )
    rows, work, symbols = [], [], []
    fixtures, nodes = {}, {}
    common = None
    for (case, layout), record, line in zip(pairs, meta["runs"], lines, strict=True):
        require(
            (case, layout) == (record["case"], record["layout"])
            and sha(line) == record["profile"],
            "different profile or order",
        )
        groups = record.get("groups")
        if strict:
            require(
                record.keys()
                == {"case", "layout", "profile", "exit", "sqlite", "groups"}
                and groups
                and re.fullmatch(DIGEST, record["sqlite"])
                and type(record["exit"]) is int
                and record["exit"] == 0,
                "missing node trace or unsuccessful capture",
            )
        report = json.loads(line)
        cfg = report["execution"]
        captures = report["captures"]
        if strict:
            require(
                report.keys()
                == {
                    "execution",
                    "fixture",
                    "spec",
                    "updates",
                    "width",
                    "captures",
                    "checks",
                    "matched",
                }
                and all(
                    type(v) is bool
                    for k in MODES[:-1]
                    for v in captures[k]["metadata"].values()
                )
                and all(
                    set(entry) == {"metadata", "activity"}
                    for entry in captures.values()
                )
                and "packed_columns" in captures["sequence"]["metadata"],
                "unexpected profile metadata",
            )
        key = (cfg, captures["eager"]["metadata"], captures["jax"]["metadata"]["jax"])
        if common is None:
            common = key
            if strict or "workers" in meta:
                provenance(meta, cfg)
            cpus = cfg["affinity"]
            require(
                cfg["workers"] == len(cpus) == len(set(cpus)) == 2
                and all(type(i) is int and i >= 0 for i in cpus)
                and cfg["machine"] == "x86_64"
                and len(cfg["accelerator"]) == 1
                and re.fullmatch(r"NVIDIA A16, [0-9.]+", cfg["accelerator"][0])
                and all(
                    re.fullmatch(DIGEST, cfg[k + "_sha256"])
                    for k in ("program", "supervised_jax", "jax_worker")
                ),
                "different execution settings",
            )
        require(
            key == common
            and fixtures.setdefault(case, report["fixture"]) == report["fixture"],
            "different worker or fixture",
        )
        row, refresh = audit(report, layout, case, groups)
        a = captures["sequence"]["activity"]
        if layout != "bound32":
            require(
                nodes.setdefault(case, a["graph_nodes"]) == a["graph_nodes"],
                "column layout changed graph node counts",
            )
        rows.append(row)
        symbols.append((case, layout, refresh))
        direct = sum(ns(a["kernel_breakdown"][name]) for name in refresh)
        work.append(
            (
                case,
                layout,
                f"{direct / 1e3:.3f}",
                f"{(ns(a['kernels']) - direct) / 1e3:.3f}",
                f"{ns(a['gpu_idle']) / 1e3:.3f}",
                f"{a['driver_memory']['device']['peak_bytes'] / 2**20:.3f}",
            )
        )
    counts_table = table(
        "Case,Layout,Graphs,Refreshes,Graph Kernels,D2H Calls,Wait APIs,Refreshes per Graph",
        rows,
    )
    work_table = table(
        "Case,Layout,Refresh Time,Graph Kernel Time,Gap Time,Device MiB", work
    )
    return "\n".join([*counts_table, "", *work_table]), symbols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", help="original capture directory")
    parser.add_argument("--symbols", action="store_true")
    parser.add_argument(
        "--directory", type=Path, default=HERE, help="archive directory"
    )
    parser.add_argument(
        "--create", action="store_true", help="pack all nine checked traces"
    )
    parser.add_argument(
        "--readme", action="store_true", help="verify tables and digest"
    )
    args = parser.parse_args()
    if args.create and not args.root:
        parser.error("--create needs an original capture directory")
    path = args.directory / "profiles.jsonl.gz"
    strict = args.create or args.readme or not args.root
    data = (
        source(args.root, strict=strict)
        if args.root
        else gzip.decompress(path.read_bytes())
    )
    rendered, symbols = check(data, strict=strict)
    if args.root and strict and path.exists():
        require(
            data == gzip.decompress(path.read_bytes()), "different original captures"
        )
    if args.readme:
        text = (args.directory / "README.md").read_text()
        require(
            sha(data) in text and all(t in text for t in rendered.split("\n\n")),
            "different digest or result tables",
        )
    if args.create and not path.exists():
        args.directory.mkdir(exist_ok=True)
        with path.open("xb") as out:
            out.write(gzip.compress(data, compresslevel=9, mtime=0))
    if args.symbols:
        for case, layout, refresh in symbols:
            print(case, layout, json.dumps(refresh, sort_keys=True))
    if strict:
        print(sha(data))
    print(rendered)


if __name__ == "__main__":
    main()
