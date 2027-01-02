"""Restore A16 panels, check their shared fixtures, and print the paired results."""

import argparse
import gzip
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _audit import SIDES, require
from archive import failures, line, restore, sha, source

WIDTH = {"rolling8": 8, "rolling32": 32, "bound32": 32}
WORKLOADS = ("ce-odd", "soft-tiny", "mse-wide")
PANEL = {f"{key}-{mode}" for key in WORKLOADS for mode in ("step", "group")}
GROUPS = {f"{key}-group" for key in WORKLOADS}
SHARED_SMOKE = {"ce-odd-group", "ce-wide-group", "mse-wide-step"}
EXPECTED = {
    "regular": PANEL,
    "gradient": PANEL,
    **dict.fromkeys(WIDTH, GROUPS),
    "smoke": SHARED_SMOKE | {"mse-odd-group", "soft-tiny-step"},
    "gradient-smoke": SHARED_SMOKE | {"soft-tiny-group"},
    "rolling8-smoke": GROUPS | {"ce-wide-group"},
}
SHAPES = {"tiny": [1, 12, 7, 3], "odd": [17, 12, 31, 3], "wide": [128, 32, 128, 8]}


def read_panel(path, raw, create):
    # The shared codec rebuilds summaries and verifies each original JSON digest.
    if raw:
        data = b"".join(map(line, source(raw, legacy_exit=True)))
    else:
        data = gzip.decompress(path.read_bytes())
    require(
        not re.search(rb"[/@\\]|(?:\d+\.){3}\d+\b", data), "unexpected path or address"
    )
    reports = restore(map(json.loads, data.splitlines()))
    if raw:
        for key, (report, status) in reports.items():
            require(
                (raw / f"{key}.json").read_bytes() == line(report)
                and (raw / f"{key}.exit").read_bytes() == f"{status}\n".encode(),
                "original JSON or exit differs",
            )
        if not create or path.exists():
            require(
                gzip.decompress(path.read_bytes()) == data, "different source panel"
            )
    return reports, data


def check_panels(panels, versions):
    require(panels.keys() == EXPECTED.keys(), "incomplete A16 archive")
    fixtures, devices, binaries = {}, set(), {}
    for mode, reports in panels.items():
        smoke = mode.endswith("smoke")
        variant = mode.removesuffix("-smoke")
        width = WIDTH.get(variant)
        repeats = (3 if width else 2) if smoke else 31
        require(reports.keys() == EXPECTED[mode], "incomplete workload set")
        for key, (report, _) in reports.items():
            objective, size, boundary = key.split("-")
            spec = report["spec"]
            e = report["execution"]
            binaries[mode] = e["program_sha256"], e["supervised_jax_sha256"]
            require(
                spec["seed"] == 41
                and spec["shape"] == SHAPES[size]
                and spec["objective"] == objective
                and report["boundary"] == boundary
                and report.get("rolling_width") == width
                and not report["powi"]
                and report["pairs"] == (1 if smoke else 12),
                "different panel settings",
            )
            require(
                e["cubecl_environments"]
                == {"rust": "q-control-" + binaries[mode][0][:16]},
                "unexpected environment label",
            )
            devices.add(
                (
                    e["machine"],
                    tuple(e["affinity"]),
                    tuple(e["accelerator"]),
                    e["jax_worker_sha256"],
                )
            )
            for t in report["trials"]:
                peer = t["jax"]
                require(
                    t["backend"] == "gpu"
                    and peer["device"] == "NVIDIA A16"
                    and peer["jax"] == versions["jax"]
                    and t["build"]["row_losses"]
                    and t["build"]["cube_adam"]
                    and t["build"]["cube_lt"] is variant.endswith("-lt")
                    and t.get("gradient_graph", False) is mode.startswith("gradient")
                    and (not width or t["build"]["profile_rolling"])
                    and len(t["times_ns"]["rust"]) == repeats,
                    "different GPU, mode, or repeat count",
                )
                require(
                    fixtures.setdefault((objective, size), t["fixture"])
                    == t["fixture"],
                    "different seed fixture",
                )
    require(
        len(devices) == 1, "different accelerator, host architecture, or JAX sources"
    )
    require(
        binaries["regular"][1] == binaries["gradient"][1],
        "different original JAX peers",
    )
    require(binaries["regular"][0] != binaries["gradient"][0], "same replay binary")
    require(binaries["rolling8"] == binaries["rolling32"], "different sequence workers")
    require(
        binaries["bound32"][0] != binaries["rolling32"][0],
        "the two width 32 runs need distinct Rust binaries",
    )
    for mode in ("regular", "gradient", "rolling8"):
        smoke = "smoke" if mode == "regular" else mode + "-smoke"
        require(binaries[mode] == binaries[smoke], "different smoke workers")


def counts(report):
    short = sum(t["matched"] for t in report["trials"])
    long = sum(t["trajectory_match"] for t in report["trials"])
    return f"{short} / {long}"


def reading(report, field):
    row = next(m for m in report["memory"] if m["metric"] == field)
    values = []
    for key in ("rust", "peer"):
        hi, seen = row[f"{key}_max_mib"], row[f"{key}_observed"]
        if hi is None:
            values.append("missing")
        else:
            coverage = "" if seen == report["pairs"] else f" ({seen}/{report['pairs']})"
            values.append(f"{hi:.2f}" + coverage)
    return " / ".join(values)


def elapsed(report):
    if report["timing"] != "descriptive":
        return ["mismatch", "-", "-", "-", "-", "-"]
    values = []
    for key in ("median_us", "p95_us", "per_second"):
        cells = [report["summary"][s][key] for s in SIDES]
        values.append(
            " / ".join(
                f"{x:,.0f}" if key == "per_second" else f"{x / 1000:.3f}" for x in cells
            )
        )
    paired = [report["paired"][k] for k in ("median", "p95")]
    values.extend(f"{p['median_ratio']:.3f}" for p in paired)
    values.append(" / ".join(str(sum(x < 1 for x in p["ratios"])) for p in paired))
    return values


def position(rows):
    """Describe the central eight ratios and split each case by worker order."""
    yield "### Ratios by Rank and Worker Order at Width 32"
    yield ""
    yield from by_order(r for r in rows if r[1] in ("rolling32", "bound32"))


def by_order(rows):
    """Summarize the ratios within each panel, keeping the two orders separate."""
    yield "| Case | Mode | Metric | Rank 3 | Median | Rank 10 | Burn First | JAX First | Lower Burn by Order |"
    yield "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for case, mode, report in rows:
        if report["timing"] != "descriptive":
            continue
        for label, key in (("P50", "median"), ("P95", "p95")):
            ratios = report["paired"][key]["ratios"]
            groups = {s: [] for s in SIDES}
            for trial, value in zip(report["trials"], ratios, strict=True):
                groups[trial["order"][0]].append(value)
            require(all(len(g) == 6 for g in groups.values()), "unbalanced positions")
            ordered = sorted(ratios)
            stats = [ordered[2], statistics.median(ordered), ordered[-3]]
            stats.extend(statistics.median(g) for g in groups.values())
            wins = " / ".join(str(sum(x < 1 for x in g)) for g in groups.values())
            cells = [case, mode, label, *(f"{x:.4f}" for x in stats), wins]
            yield "| " + " | ".join(cells) + " |"


def tables(panels):
    rows = [
        (case, mode, reports[case][0])
        for case in sorted(PANEL)
        for mode, reports in panels.items()
        if not mode.endswith("smoke") and case in reports
    ]
    yield "| Case | Mode | P50 | P95 | Rows per Second | Paired P50 | Paired P95 | Lower Burn Counts |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for case, mode, r in rows:
        yield "| " + " | ".join([case, mode, *elapsed(r)]) + " |"
    yield ""
    yield from position(rows)
    yield ""
    yield "### Unpaired Changes from Width 8 to 32"
    yield ""
    yield "| Case | Burn P50 | Burn P95 | JAX P50 | JAX P95 | Burn Request | JAX Request |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for case in sorted(GROUPS):
        runs = [panels[m][case][0] for m in ("rolling8", "rolling32")]
        if any(r["timing"] != "descriptive" for r in runs):
            continue
        changes, requests = [], []
        for side in SIDES:
            a, b = [r["summary"][side] for r in runs]
            changes.extend(
                f"{100 * (b[k] / a[k] - 1):+.2f}%" for k in ("median_us", "p95_us")
            )
            x, y = [
                statistics.median(t["first_call_ns"][side] for t in r["trials"])
                for r in runs
            ]
            requests.append(f"{(y - x) / 1e6:+.2f} ms")
        yield "| " + " | ".join([case, *changes, *requests]) + " |"
    yield ""
    yield "### First Request in Milliseconds"
    yield ""
    yield "| Case | Mode | Minimum | Median | Maximum | Median Paired Ratio |"
    yield "| --- | --- | ---: | ---: | ---: | ---: |"
    for case, mode, r in rows:
        if mode not in WIDTH or r["timing"] != "descriptive":
            continue
        blocks = [[t["first_call_ns"][s] for t in r["trials"]] for s in SIDES]
        cells = [
            " / ".join(f"{stat(b) / 1e6:,.2f}" for b in blocks)
            for stat in (min, statistics.median, max)
        ]
        ratio = statistics.median(x / y for x, y in zip(*blocks, strict=True))
        yield "| " + " | ".join([case, mode, *cells, f"{ratio:.4f}"]) + " |"
    yield ""
    yield "### Process Memory and Numerical Checks"
    yield ""
    yield "| Case | Mode | Peak RSS | Device Sample | Checks | Loss Gap | Parameter Gap | Score Gap |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows.extend(
        (key, mode, r)
        for mode, reports in panels.items()
        if mode.endswith("smoke")
        for key, (r, _) in reports.items()
    )
    for case, mode, r in rows:
        gaps = [
            max(
                c["gap"][k]["max_abs"]
                for t in r["trials"]
                for c in t["checks"].values()
            )
            for k in ("losses", "params", "scores")
        ]
        values = [
            case,
            mode,
            reading(r, "peak_mib"),
            reading(r, "gpu_resident_mib"),
            counts(r),
            *(f"{x:.5g}" for x in gaps),
        ]
        yield "| " + " | ".join(values) + " |"
    bad = list(
        failures(
            {
                f"{mode} {case}": value
                for mode, reports in panels.items()
                for case, value in reports.items()
            }
        )
    )
    if bad:
        yield ""
        yield "### Failed Checks at 129 Updates"
        yield ""
        yield "| Case | Pairs | Misses | First Step | Peak Step | Loss Gap | Parameter Gap | Score Gap | Labels Changed |"
        yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        yield from bad


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=HERE, help="archive directory")
    for mode in EXPECTED:
        cli.add_argument(
            "--" + mode, type=Path, help="verify against this raw panel directory"
        )
    cli.add_argument(
        "--create",
        action="store_true",
        help="write any missing archives from the supplied originals",
    )
    cli.add_argument("--readme", action="store_true", help="check tables and digests")
    args = cli.parse_args()
    directory = args.directory
    versions = (directory / "versions.txt").read_bytes()
    panels, pending = {}, {}
    digests = [sha(versions)]
    for mode in EXPECTED:
        path = directory / f"{mode}.jsonl.gz"
        raw = getattr(args, mode.replace("-", "_"))
        panels[mode], data = read_panel(path, raw, args.create)
        digests.append(sha(data))
        if not path.exists():
            pending[path] = data
    check_panels(panels, dict(x.split() for x in versions.decode().splitlines()))
    text = "\n".join(tables(panels))
    if args.readme:
        doc = (directory / "README.md").read_text()
        require(
            text in doc and all(x in doc for x in digests), "stale tables or digests"
        )
    for path, data in pending.items():
        with path.open("xb") as out:
            out.write(gzip.compress(data, compresslevel=9, mtime=0))
        require(gzip.decompress(path.read_bytes()) == data, "gzip mismatch")
    print(text)


if __name__ == "__main__":
    main()
