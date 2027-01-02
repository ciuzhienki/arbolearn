"""Recompute A16 graph and refresh intervals from the archived timeline."""

import argparse
import csv
import gzip
import json
import re
import sys
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]

from control_profile_trace import distribution
from review import check, ns, require, sha

ARCHIVE = HERE / "windows.jsonl.gz"


def source(root):
    out = root / "out"
    raw = (root / "wins2" / "windows.json").read_bytes()
    manifest = (out / "win-worker8.sha256").read_bytes()
    workers = {}
    for line in manifest.decode().splitlines():
        digest, path = line.split()
        name = Path(path).name
        require(
            name not in workers and re.fullmatch("[0-9a-f]{64}", digest), "bad manifest"
        )
        workers[name] = digest
    meta = {
        "workers": workers,
        "manifest": sha(manifest),
        "report": sha(raw),
        "nsys": sha((out / "nsys8.txt").read_bytes()),
        "packages": sha((out / "versions.txt").read_bytes()),
    }
    return (json.dumps(meta, separators=(",", ":")) + "\n").encode() + raw


def restore(data):
    require(
        not re.search(rb"[/@\\]|(?:\d+\.){3}\d+\b", data), "unexpected path or address"
    )
    head, raw = data.splitlines(keepends=True)
    meta, report = json.loads(head), json.loads(raw)
    previous = gzip.decompress((HERE.parent / "profiles.jsonl.gz").read_bytes())
    refs = check(previous)
    provenance = json.loads(previous.splitlines()[0])
    require(
        meta["report"] == sha(raw)
        and meta["nsys"] == provenance["sha256"]["nsys.txt"]
        and meta["packages"]
        == sha((HERE.parents[1] / "archive/gpu/versions.txt").read_bytes())
        and meta["workers"].keys()
        == provenance["workers"].keys() | {"windows.py", "variants.py"}
        and meta["workers"]["ml4"] == report["execution"]["program_sha256"]
        and meta["workers"]["capture.py"] == provenance["workers"]["capture.py"],
        "different reports or inputs",
    )
    runs = report["runs"]
    require(runs.keys() == refs.keys(), "missing workload")
    for case, run in runs.items():
        prior = refs[case]
        require(
            report["execution"]
            == {k: v for k, v in prior["execution"].items() if "jax" not in k}
            and run["spec"] == prior["spec"]
            and run["fixture"] == prior["fixture"],
            "different build, host or fixture",
        )
        require(
            tuple(run["captures"]) == ("8", "32", "4", "16")
            and set(run["checks"]) == {"32", "4", "16"},
            "wrong widths",
        )
        for width, row in run["checks"].items():
            require(
                row[width] == row["8"] == prior["checks"]["sequence"]["rust"]
                and row["close"] is row["first_loss_ok"] is True
                and row.get("disagreements", 0) == 0
                and all(
                    row["gap"][k] == {"first": None, "max_abs": 0}
                    for k in ("losses", "params", "scores")
                ),
                "numerical mismatch",
            )
    return runs


def analyze(case, width, capture, details):
    a, t = capture["activity"], capture["timeline"]
    api, runs = t["api"], t["kernels"]
    require(
        api == sorted(api)
        and api[0][0] == 0
        and api[0][2] == "cuProfilerStart"
        and api[-2][2] == "cuProfilerStop"
        and api[-1][2] == "cuCtxSynchronize"
        and api[-1][0] >= api[-2][1]
        and runs[-1]["end"] <= api[-2][0]
        and all(end >= start for start, end, _ in api),
        "invalid capture boundary",
    )
    require(
        a["api"]
        == {
            k: distribution(b - s for s, b, n in api if n == k)
            for k in {n for _, _, n in api}
        },
        "API timeline differs",
    )
    launches = [(s, b) for s, b, n in api if n == "cuGraphLaunch"]
    direct, graphs = runs[::2], runs[1::2]
    nodes = a["graph_nodes"]["kernel"]
    copies = a["transfers"]["dtoh"]
    require(
        len(launches) == a["graph_launches"] == copies["calls"] == 32 // width
        and copies["bytes"] == 128
        and set(a["transfers"]) == {"dtoh"}
        and sum(r["count"] for r in graphs) == nodes["calls"]
        and sum(r["count"] for r in runs) == a["kernels"]["calls"]
        and sum(r["work"] for r in runs) == ns(a["kernels"])
        and ns(a["kernels"]) + copies["ns"] == round(a["gpu_busy_ms"] * 1e6),
        "invalid totals",
    )
    refresh = [
        r for k, r in a["kernel_breakdown"].items() if k.startswith("refresh_kernel_")
    ]
    require(
        sum(d["count"] for d in direct)
        == sum(r["calls"] for r in refresh)
        == a["api"]["cuLaunchKernel"]["calls"]
        and sum(d["work"] for d in direct) == sum(map(ns, refresh)),
        "wrong refresh totals",
    )

    first, last = direct[0], None
    # Later refreshes add a report to 13 state and schedule tensors plus two inputs per step.
    for i, (d, g, (start, end)) in enumerate(
        zip(direct, graphs, launches, strict=True)
    ):
        require(
            d["recorded"] is False
            and g["recorded"] is True
            and d["count"] == (13 + 2 * width + (i > 0) + 7) // 8
            and g["count"] == nodes["distinct_ids"]
            and (last is None or last <= d["start"])
            and d["end"] <= g["start"]
            and 0 <= d["start"]
            and start <= g["start"]
            and all(0 < r["work"] <= r["end"] - r["start"] for r in (d, g)),
            "unexpected kernel order or count",
        )
        details.append(
            [
                case,
                width,
                i + 1,
                start,
                end,
                *(r[k] for r in (d, g) for k in ("count", "start", "end", "work")),
                *(r["end"] - r["start"] - r["work"] for r in (d, g)),
                g["start"] - d["end"],
                g["start"] - end,
            ]
        )
        last = g["end"]
    start, end = launches[0]
    intro = [
        case,
        width,
        first["count"],
        first["start"],
        first["work"],
        first["end"] - first["start"],
        graphs[0]["start"] - first["end"],
        end - start,
        sum(b - a for a, b in launches),
        graphs[0]["start"] - end,
    ]
    spans = [case, width, len(graphs), nodes["distinct_ids"]]
    for series in (direct, graphs):
        spans.extend(
            (
                sum(r["work"] for r in series),
                sum(r["end"] - r["start"] - r["work"] for r in series),
            )
        )
    spans.append(sum(v["start"] - u["end"] for u, v in pairwise(runs)))
    require(
        sum(spans[4:]) == last - first["start"] < round(a["gpu_span_ms"] * 1e6),
        "kernel span differs",
    )
    return intro, spans


def table(header, rows, labels):
    yield "| " + " | ".join(header.split(",")) + " |"
    yield "| --- |" + " ---: |" * header.count(",")
    for row in rows:
        yield (
            "| "
            + " | ".join(
                [*map(str, row[:labels]), *(f"{v / 1000:.3f}" for v in row[labels:])]
            )
            + " |"
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--create", action="store_true")
    cli.add_argument(
        "--segments", action="store_true", help="emit all 45 launches as CSV in ns"
    )
    args = cli.parse_args()
    if args.create and not args.raw:
        cli.error("--create requires --raw")
    data = source(args.raw) if args.create else gzip.decompress(ARCHIVE.read_bytes())
    if args.raw and not args.create:
        require(source(args.raw) == data, "original reports differ")
    details = []
    starts, spans = zip(
        *(
            analyze(case, w, run["captures"][str(w)], details)
            for case, run in restore(data).items()
            for w in (4, 8, 16, 32)
        ),
        strict=True,
    )
    tables = [
        "\n".join(
            table(
                "Case,Width,Refreshes,First Start,Work,Span,To Graph,First API,All Graph APIs,Start Offset",
                starts,
                3,
            )
        ),
        "\n".join(
            table(
                "Case,Width,Launches,Nodes,Direct Work,Direct Gaps,Graph Work,Graph Gaps,Between",
                spans,
                4,
            )
        ),
    ]
    doc = (HERE / "README.md").read_text()
    require(
        sha(data) in doc and all(t in doc for t in tables), "stale digest or tables"
    )
    if args.create:
        with ARCHIVE.open("xb") as out:
            out.write(gzip.compress(data, compresslevel=9, mtime=0))
    if args.segments:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "width",
                "launch",
                "api_start",
                "api_end",
                *(
                    f"{p}_{k}"
                    for p in ("direct", "graph")
                    for k in ("count", "start", "end", "work")
                ),
                "direct_gaps",
                "graph_gaps",
                "to_graph",
                "start_offset",
            ]
        )
        writer.writerows(details)
    else:
        print(sha(data), *tables, sep="\n\n")


if __name__ == "__main__":
    main()
