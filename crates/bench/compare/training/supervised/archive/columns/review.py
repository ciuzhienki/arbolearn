"""Rebuild each A16 input layout against its own JAX peers. Standard library only."""

import argparse
import gzip
import json
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]

from _audit import SIDES, require
from archive import sha
from controls.columns.review import protocol
from controls.review import CASES, check_build, table
from gpu import review as gpu

LAYOUTS = {"plain8": (8, False), "columns8": (8, True), "bound32": (32, False)}


def check_panels(panels, files, versions):
    """The shared reader already checks every report's boundaries and numerics."""
    require(
        panels.keys() == LAYOUTS.keys()
        and all(reports.keys() == gpu.GROUPS for reports in panels.values()),
        "incomplete panel",
    )
    require(
        {"supervised", "panel.py", "_fixture.py", "_review.py", "jax_peer.py"}
        <= files.keys()
        and all(re.fullmatch(r"[a-f0-9]{64}", h) for h in files.values()),
        "missing worker hashes",
    )
    original = panels["plain8"]["ce-odd-group"][0]
    common = original["execution"].copy()
    common.pop("rolling_width")
    cpus, devices = common["affinity"], common["accelerator"]
    digest = files["supervised"]
    require(
        common["program_sha256"] == digest
        and common["supervised_jax_sha256"] == files["jax_peer.py"]
        and re.fullmatch(r"[a-f0-9]{64}", common["jax_worker_sha256"])
        and common["cubecl_environments"] == {"rust": "q-control-" + digest[:16]}
        and common["machine"] == "x86_64"
        and len(cpus) == len(set(cpus)) == 2
        and all(type(x) is int and x >= 0 for x in cpus)
        and len(devices) == 1
        and re.fullmatch(r"NVIDIA A16, [0-9]+(?:\.[0-9]+)+", devices[0]),
        "unexpected worker, affinity, or accelerator",
    )
    build = original["trials"][0]["build"]
    check_build(build)
    require(
        build["cpu_plan"] is build["cpu_fast"] is False
        and build["fusion"] is build["autotune"] is False
        and build["profile_graph"] is True
        and build["packed_columns"] is False,
        "unexpected base build",
    )
    fixtures = {}
    for name, (width, columns) in LAYOUTS.items():
        reports = panels[name]
        execution = common | {"rolling_width": width}
        if columns:
            execution["packed_columns"] = True
        for key, (report, _) in reports.items():
            spec = report["spec"]
            require(
                report["execution"] == execution
                and report["powi"] is False
                and report["pairs"] == 12
                and spec["objective"] == key.partition("-")[0]
                and spec["shape"] == CASES[key.removesuffix("-group")]
                and spec["seed"] == 41,
                f"unexpected {name} {key} settings",
            )
            for trial in report["trials"]:
                peer = trial["jax"]
                setup = (trial["rust_setup_ns"], peer["setup_ns"])
                require(
                    trial["build"] == build | {"packed_columns": columns}
                    and all(type(x) is bool for x in trial["build"].values())
                    and peer["device"] == "NVIDIA A16"
                    and peer["jax"] == versions["jax"]
                    and len(trial["times_ns"]["rust"]) == 31
                    and all(type(x) is int and x > 0 for x in setup)
                    and fixtures.setdefault(key, trial["fixture"]) == trial["fixture"],
                    f"different {name} {key} build, timing, device, or fixture",
                )


def startup(report):
    if report["timing"] != "descriptive":
        return ["-", "-"]
    trials = report["trials"]
    setup = [
        median(t["rust_setup_ns"] for t in trials),
        median(t["jax"]["setup_ns"] for t in trials),
    ]
    first = [median(t["first_call_ns"][s] for t in trials) for s in SIDES]
    return [" / ".join(f"{x / 1e6:,.2f}" for x in pair) for pair in (setup, first)]


def clocks(report):
    ranges = []
    for side in SIDES:
        values = [x for t in report["trials"] for x in t["sm_mhz"][side]]
        observed = [x for x in values if x is not None]
        if not observed:
            ranges.append("missing")
            continue
        low, high = min(observed), max(observed)
        cell = str(low) if low == high else f"{low} to {high}"
        if len(observed) < len(values):
            cell += f" ({len(observed)}/{len(values)})"
        ranges.append(cell)
    return " / ".join(ranges)


def precision(report):
    trials = report["trials"]
    missed = [
        sum(not t[key] for t in trials) for key in ("matched", "trajectory_match")
    ]
    gaps = [
        max(c["gap"][k]["max_abs"] for t in trials for c in t["checks"].values())
        for k in ("losses", "params", "scores")
    ]
    metrics = (
        ("rmse", "mae") if report["spec"]["objective"] == "mse" else ("ce", "accuracy")
    )
    last = [t["checks"]["129"] for t in trials]
    results = [
        " / ".join(f"{median(t[s]['quality'][k] for t in last):.6f}" for s in SIDES)
        for k in metrics
    ]
    return [*missed, *(f"{x:.5g}" for x in gaps), *results]


def tables(panels):
    rows = [
        (case, name, panels[name][case + "-group"][0])
        for case in CASES
        for name in LAYOUTS
    ]
    yield from table(
        "Case,Layout,P50,P95,Rows per Second,Paired P50,Paired P95,Lower Burn Counts",
        ([case, name, *gpu.elapsed(r)] for case, name, r in rows),
    )
    yield ""
    yield from table(
        "Case,Layout,Setup,First Request,Peak RSS,Device Sample,Clock Range",
        (
            [
                case,
                name,
                *startup(r),
                gpu.reading(r, "peak_mib"),
                gpu.reading(r, "gpu_resident_mib"),
                clocks(r),
            ]
            for case, name, r in rows
        ),
    )
    yield ""
    yield from table(
        "Case,Layout,Failed through 33,Failed at 129,Loss Gap,Parameter Gap,Score Gap,CE or RMSE,Accuracy or MAE",
        ([case, name, *precision(r)] for case, name, r in rows),
    )
    yield ""
    yield from gpu.by_order(rows)


def read(raw, directory):
    versions = (raw or directory) / "versions.txt"
    package_data = versions.read_bytes()
    saved = directory / versions.name
    if raw and saved.exists():
        require(saved.read_bytes() == package_data, "different package list")
    packages = dict(x.split() for x in package_data.decode().splitlines())
    require(
        len(packages) == len(package_data.splitlines())
        and all(re.fullmatch(r"[\w.+-]+", x) for x in (*packages, *packages.values())),
        "invalid package list",
    )
    panels, files = {}, None
    archives = {"versions.txt": package_data}
    if raw:
        failures = [
            f"{path.relative_to(raw)} = {path.read_text().strip()}"
            for path in raw.glob("*/*.exit")
            if path.read_bytes() not in (b"0\n", b"1\n")
        ]
        require(not failures, f"operational failures: {failures}")
        manifest = (raw / "worker.sha256").read_bytes()
    for name in LAYOUTS:
        path = directory / f"{name}.jsonl.gz"
        root = raw / name if raw else None
        if raw:
            require((root / "hashes").read_bytes() == manifest, "different manifests")
        panels[name], data = gpu.read_panel(path, root, create=bool(raw))
        hashes = json.loads(data.partition(b"\n")[0])["hashes"]
        if files is None:
            files = hashes
        require(files == hashes, "different sources between layouts")
        archives[path.name] = data
    check_panels(panels, files, packages)
    return panels, archives


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="verify the original panel directory")
    cli.add_argument("--directory", type=Path, default=HERE, help="archive directory")
    cli.add_argument(
        "--create", action="store_true", help="pack missing files from --raw"
    )
    cli.add_argument("--readme", action="store_true", help="check tables and digests")
    args = cli.parse_args()
    if args.create and not args.raw:
        cli.error("--create requires --raw")
    panels, archives = read(args.raw, args.directory)
    digests = {
        "protocol.md": protocol(),
        **{k.removesuffix(".gz"): sha(v) for k, v in archives.items()},
    }
    output = "\n".join(tables(panels))
    if args.readme:
        text = (args.directory / "README.md").read_text()
        require(
            all(x in text for x in digests.values())
            and all(t in text for t in output.split("\n\n")),
            "different archive, protocol, or results tables",
        )
    if args.create:
        args.directory.mkdir(exist_ok=True)
        for filename, data in archives.items():
            path = args.directory / filename
            if not path.exists():
                with path.open("xb") as dest:
                    dest.write(
                        gzip.compress(data, mtime=0) if path.suffix == ".gz" else data
                    )
    for name, digest in digests.items():
        print(digest, name)
    print(output)


if __name__ == "__main__":
    main()
