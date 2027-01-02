"""Audit the paired A16 grouped gradient checks without a GPU or Python packages."""

import argparse
import lzma
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from controls import review as shared
from controls.columns import review as columns
from controls.review import SIDES, require, sha, table

ARCHIVE = HERE / "runs.jsonl.xz"
WORKERS = ("optimized", "reference")
MANIFESTS = {key: key + ".sha256" for key in WORKERS}


def protocol():
    digest = sha((HERE / "protocol.md").read_bytes())
    require(
        (HERE / "protocol.sha256").read_text().split() == [digest, "protocol.md"],
        "changed protocol",
    )
    return digest


def source(root):
    return shared.pack(
        root,
        {"guard": "guard"},
        MANIFESTS,
        {
            "versions.txt": sha((root / "versions.txt").read_bytes()),
            "protocol.md": protocol(),
        },
    )


def workers(meta):
    hashes = meta["sha256"]
    files = meta["workers"]
    require(
        set(hashes) == {"protocol.md", "versions.txt", "guard", *MANIFESTS.values()}
        and hashes["protocol.md"] == protocol()
        and hashes["versions.txt"] == sha((columns.HERE / "versions.txt").read_bytes())
        and files.keys() == MANIFESTS.keys()
        and all(k in files[k] for k in WORKERS)
        and all(
            re.fullmatch("[a-f0-9]{64}", v)
            for group in (hashes, *files.values())
            for v in group.values()
        ),
        "invalid protocol, packages or worker manifest",
    )
    left, right = (files[k][k] for k in WORKERS)
    scripts = {k: v for k, v in files["optimized"].items() if k != "optimized"}
    require(
        left != right
        and {"variants.py", "panel.py", "_review.py"} <= scripts.keys()
        and all(re.fullmatch(r"\w+\.py", name) for name in scripts)
        and files["reference"] == scripts | {"reference": right},
        "expected two different binaries and identical controllers",
    )
    return left, right


def check(report, status, binaries):
    cfg = report["execution"]
    cpus = cfg["affinity"]
    require(
        cfg["machine"] == "x86_64"
        and cfg["workers"] == len(cpus) == len(set(cpus)) == 2
        and all(type(i) is int and i >= 0 for i in cpus)
        and len(cfg["accelerator"]) == 1
        and re.fullmatch(r"NVIDIA A16, [0-9]+(?:\.[0-9]+)+", cfg["accelerator"][0])
        and (cfg["program_sha256"], cfg["reference_sha256"]) == binaries
        and cfg["cubecl_environments"]
        == {
            k: "q-control-" + sha256[:16]
            for k, sha256 in zip(SIDES, binaries, strict=True)
        }
        and "cpu_plan" not in cfg
        and cfg["packed_columns"].keys() == report["rolling"].keys() == set(SIDES)
        and all(cfg["packed_columns"][k] is True for k in SIDES)
        and all(type(v) is int and v == 8 for v in report["rolling"].values()),
        "unexpected worker, device or layout",
    )
    trials = report["trials"]
    shared.check_trials(
        trials, status, {}, start=8501, clock_mhz=None, keep_failures=True
    )
    build = trials[0]["build"]["rust"]
    shared.check_build(build)
    require(
        all(
            build[k]
            for k in (
                "profile_graph",
                "grouped_adam",
                "packed_columns",
                "packed_checks",
            )
        )
        and not any(build[k] for k in ("cpu_plan", "cpu_fast", "fusion")),
        "wrong CUDA features",
    )
    for t in trials:
        require(
            t["build"] == dict.fromkeys(SIDES, build)
            and all(type(v) is bool for b in t["build"].values() for v in b.values()),
            "different worker flags",
        )
        for row in t["checks"].values():
            if row["gap"]["scores"]["max_abs"] == 0:
                require(
                    row["rust"]["quality"] == row["reference"]["quality"]
                    and not row.get("disagreements"),
                    "inconsistent quality",
                )


def restore(data):
    meta, reports = shared.unpack(data)
    require(list(reports) == ["guard"], "unexpected comparison")
    check(reports["guard"], meta["exits"]["guard"], workers(meta))
    return reports


def by_order(reports):
    # Keep the full-case numerical gate even when splitting pairs by order.
    for (_, case), trials in shared.group_cases(reports).items():
        if not shared.eligible(trials):
            yield [case, "both", "withheld", "-"]
            continue
        for first in SIDES:
            pairs = [t for t in trials if t["order"][0] == first]
            require(len(pairs) == 6, "unbalanced order")
            yield [case, first, *shared.timing(pairs)[3:5]]


def tables(reports):
    yield from columns.tables(reports)
    yield ""
    yield from table("Case,First Worker,Paired Ratios,Lower Counts", by_order(reports))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="check original reports directly")
    cli.add_argument("--create", action="store_true", help="write a missing archive")
    cli.add_argument(
        "--readme", action="store_true", help="also verify tables with --raw"
    )
    args = cli.parse_args()
    if args.create and not args.raw:
        cli.error("--create needs --raw")
    data = source(args.raw) if args.raw else lzma.decompress(ARCHIVE.read_bytes())
    output = "\n".join(tables(restore(data)))
    if not args.raw or args.readme:
        doc = (HERE / "README.md").read_text()
        require(
            sha(data) in doc and all(t in doc for t in output.split("\n\n")),
            "different archive or tables",
        )
    if args.raw and (args.create or args.readme) and ARCHIVE.exists():
        require(data == lzma.decompress(ARCHIVE.read_bytes()), "different raw data")
    elif args.create:
        with ARCHIVE.open("xb") as out:
            out.write(lzma.compress(data, preset=3))
    print(sha(data))
    print(output)
