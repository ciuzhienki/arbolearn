# usage: python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]
"""Check the single-seed trace and reconstruct both historical endpoint pairs."""

import argparse
import csv
import json
import lzma
import math
import re
import struct
import sys
from pathlib import Path

import analysis as a
import build
import readout
import runner
from analysis import model, require

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(build.window.HERE))
import panel

USAGE = "python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]"
FILE = "aarch64.json.xz"


def inventory():
    paths = [
        HERE / name
        for name in (
            "source.sha256",
            "runner.py",
            "review.py",
            "analysis.py",
            "readout.py",
            "test_review.py",
        )
    ]
    paths.append(HERE.parent / "single/arithmetic.py")
    return "".join(
        f"{panel.digest(path)}  {path.relative_to(build.window.ROOT)}\n"
        for path in sorted(paths)
    )


def settings(meta):
    panel.fields(meta, "build cpu python libc runner")
    cfg = meta["build"]
    panel.fields(
        cfg, "arch binary cargo compiler_trace cross flags rustc source zig study"
    )
    for k in ("binary", "compiler_trace"):
        panel.sha(cfg[k])
    require(
        cfg["arch"] == "aarch64"
        and cfg["flags"] == [*panel.FLAGS, "aarch64-unknown-linux-gnu"]
        and cfg["source"] == (build.window.HERE / "base.sha256").read_text().split()[0]
        and cfg["study"] == runner.sha(build.registered())
        and meta["runner"] == panel.digest(HERE / "runner.py")
        and meta["cpu"] == {"CPU implementer": "0x41", "CPU part": "0xd0c"}
        and re.fullmatch(r"3\.1[1-5]\.\d+", meta["python"])
        and re.fullmatch(r"glibc [0-9]+\.[0-9]+", meta["libc"])
        and all(
            re.fullmatch(r"[A-Za-z0-9 ()+._-]+", cfg[k])
            for k in ("cargo", "rustc", "zig", "cross")
        ),
        "deployment identity",
    )


def endpoint(item):
    panel.fields(item, "greedy state losses")
    panel.sha(item["losses"])
    panel.sha(item["state"])
    require(len(item["greedy"]) == 2, "both policies required")
    for menu in item["greedy"]:
        require(
            len(menu) == 13
            and all(
                type(v) is int and 0 <= v < min(5, 13 - i) for i, v in enumerate(menu)
            ),
            "illegal decision",
        )


def anchors(header):
    panel.fields(header, "seed replay anchors")
    replay, rows = model.replay(a.SEED, "mix")
    require(
        type(header["seed"]) is int
        and header["seed"] == a.SEED
        and header["replay"] == replay
        and rows[31][:2] == (4, {0}),
        "wrong replay",
    )
    cursor, pair, resume = header["anchors"]
    for item in (cursor, pair, resume):
        endpoint(item)
    require(cursor == pair, "original control mismatch")
    with (build.window.HERE / "mismatch.tsv").open() as stream:
        old = list(csv.DictReader(stream, delimiter="\t"))
    require(
        [row["field"] for row in old] == ["losses", "state"], "historical endpoints"
    )
    for row in old:
        key = row["field"]
        require(
            row["seed"] == str(a.SEED)
            and row["workload"] == "mix"
            and row["trial"] == "3"
            and (cursor[key], resume[key]) == (row["cursor"], row["resume"]),
            "historical mismatch did not reproduce; attribution remains open",
        )
    return rows


def steps(trace, mode, rows):
    expected = a.widths(mode, rows)
    observed = trace["steps"]
    require(len(observed) == model.STEPS, "trace length")
    losses = bytearray()
    for i, (row, width) in enumerate(zip(observed, expected, strict=True)):
        require(
            len(row) == 14
            and all(type(x) is int for x in row[:5])
            and row[:4] == [i + 1, i + 1, rows[i][0], width]
            and 0 <= row[4] < 0x7F800000,
            "clock, width, or loss",
        )
        for value in row[5:]:
            panel.sha(value)
        losses.extend(struct.pack("<II", row[4], row[4]))
        if (i + 1) % 28 == 0:
            require(row[13] == row[12], "target copy missing")
        elif i:
            require(row[13] == observed[i - 1][13], "unexpected target change")
    require(runner.sha(losses) == trace["footer"]["endpoint"]["losses"], "loss digest")


def raw(encoded, n, expected):
    data = bytes.fromhex(encoded)
    require(len(data) == 4 * n and runner.sha(data) == expected, "tensor digest")
    require(all(map(math.isfinite, struct.unpack(f"<{n}f", data))), "non-finite tensor")
    return data


def tensors(trace):
    rows = trace["steps"]
    saved = trace["tensors"]
    panel.fields(saved, "online target hidden decisions final")
    for key, j in (("online", 12), ("target", 13)):
        raw(saved[key], model.PARAMS, rows[30][j])
    raw(saved["hidden"], 4 * 127, rows[31][5])
    for encoded, digest in zip(saved["decisions"], rows[31][6:9], strict=True):
        raw(encoded, 4, digest)
    values = [
        raw(x, model.PARAMS, k)
        for x, k in zip(saved["final"], rows[-1][10:], strict=True)
    ]
    require(min(struct.unpack("<2418f", values[1])) >= 0, "negative second moment")
    require(
        a.state(values) == trace["footer"]["endpoint"]["state"], "final state digest"
    )


def trace_info(trace, mode, initial):
    panel.fields(trace, "steps tensors footer")
    foot = trace["footer"]
    panel.fields(foot, "id cuts restarts layout projected initial endpoint")
    endpoint(foot["endpoint"])
    panel.sha(foot["initial"])
    layout, refresh, positions = a.layout(mode)
    require(
        type(foot["id"]) is type(foot["restarts"]) is int
        and foot["id"] == mode
        and all(type(cut) is int for cut in foot["cuts"])
        and foot["cuts"] == a.cuts(mode)
        and foot["restarts"] == len(foot["cuts"])
        and foot["initial"] == initial
        and foot["layout"] == layout,
        "trace identity or layout",
    )
    projected = foot["projected"]
    if mode == 8:
        require(projected is None, "unexpected cursor target table")
    else:
        panel.fields(projected, "refresh index activation")
        require(
            type(projected["refresh"]) is type(projected["index"]) is int
            and (projected["refresh"], projected["index"]) == refresh
            and len(projected["activation"]) == 127
            and all(
                type(x) is int and 0 <= x < 0x7F800000 for x in projected["activation"]
            ),
            "target projection",
        )
    return {
        "mode": mode,
        "cuts": ",".join(map(str, foot["cuts"])),
        "layout": layout,
        "rows_32": trace["steps"][31][3],
        "rows_197": trace["steps"][196][3],
        "rows_290": trace["steps"][289][3],
        "refresh": refresh[0] if refresh else "",
        "target_slot": refresh[1] if refresh else "",
        "order_290": ",".join(map(str, positions[-1])) if positions else "",
        "losses": foot["endpoint"]["losses"],
        "state": foot["endpoint"]["state"],
    }


def rounding(traces):
    for network in ("online", "target"):
        reference = None
        for mode, trace in enumerate(traces):
            if network == "target" and mode == 8:
                continue
            saved = trace["tensors"]
            actual = (
                a.activations(bytes.fromhex(saved["hidden"]))
                if network == "online"
                else [trace["footer"]["projected"]["activation"]]
            )
            if reference is None:
                reference = actual
            expected = a.projection(bytes.fromhex(saved[network]))
            for row, (values, baseline) in enumerate(
                zip(actual, reference, strict=True)
            ):
                checks = [
                    (x == f, x == s) for x, (f, s) in zip(values, expected, strict=True)
                ]
                changed = [
                    i
                    for i, (x, y) in enumerate(zip(values, baseline, strict=True))
                    if x != y
                ]
                yield {
                    "network": network,
                    "mode": mode,
                    "row": row,
                    "both": checks.count((True, True)),
                    "fused_only": checks.count((True, False)),
                    "split_only": checks.count((False, True)),
                    "neither": checks.count((False, False)),
                    "changed": len(changed),
                    "columns": ",".join(map(str, changed)),
                }


def table(rows):
    columns = list(rows[0])
    return (
        "\n".join(
            ["\t".join(columns), *("\t".join(str(r[k]) for k in columns) for r in rows)]
        )
        + "\n"
    )


def summarize(record):
    panel.fields(record, "metadata header traces")
    settings(record["metadata"])
    rows = anchors(record["header"])
    traces = record["traces"]
    require(len(traces) == 10, "ten traces required")
    layout = []
    for i, trace in enumerate(traces):
        layout.append(trace_info(trace, i, traces[0]["footer"]["initial"]))
        steps(trace, i, rows)
        tensors(trace)
    for i, anchor in zip((8, 0, 7), record["header"]["anchors"], strict=True):
        require(
            traces[i]["footer"]["endpoint"] == anchor,
            "instrumentation changed endpoint",
        )
    diffs = []
    for x, y, changes in a.contrasts(traces):
        entry = {"reference": x, "mode": y}
        for name, (first, count) in changes.items():
            entry[f"{name}_first"] = first
            entry[f"{name}_count"] = count
        base, candidate = (traces[i]["footer"]["endpoint"]["greedy"] for i in (x, y))
        for name, original, other in zip(
            ("online", "target"), base, candidate, strict=True
        ):
            entry[f"{name}_decisions"] = sum(
                l != r for l, r in zip(original, other, strict=True)
            )
        diffs.append(entry)
    return {
        "cases.tsv": table(layout),
        "changes.tsv": table(diffs),
        "rounding.tsv": table(list(rounding(traces))),
        "readout.tsv": table(list(readout.checks(traces))),
        "checks.tsv": table([a.attribution(traces)]),
    }


def records(folder):
    path = folder / FILE
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and list(folder.iterdir()) == [path]
        and path.is_file()
        and not path.is_symlink(),
        "missing or extra trace evidence",
    )
    with lzma.open(path) as stream:
        data = stream.read(8_000_001)
    require(len(data) <= 8_000_000, "unexpected trace size")
    out = summarize(json.loads(data))
    out["records.sha256"] = f"{panel.digest(path)}  {FILE}\n"
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--sources", action="store_true")
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    if args.sources:
        build.window.registered()
    require(
        inventory() == (HERE / "analysis.sha256").read_text(),
        "analysis source mismatch",
    )
    results = records(args.records)
    if args.export:
        args.export.mkdir()
    for name, data in results.items():
        if args.export:
            (args.export / name).write_text(data)
        else:
            require((HERE / name).read_text() == data, f"changed {name}")
    print(
        "Verified historical endpoints and ten traces. The original study remains stopped."
    )


if __name__ == "__main__":
    main()
