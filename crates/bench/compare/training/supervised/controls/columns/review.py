"""Audit the paired CUDA input layouts using only the standard library."""

import argparse
import lzma
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[2])]

from control_metrics import ATOL, RTOL
from controls import review as shared
from controls.review import SIDES, require, sha, table

PRIMARY = "columns8-plain8"
SECONDARY = "bound32-columns8"
# Widths and packed-column flags in candidate, reference order.
RUNS = {PRIMARY: ((8, 8), (True, False)), SECONDARY: ((32, 8), (False, True))}
START = 7711


def protocol():
    digest = sha((HERE / "protocol.md").read_bytes())
    require(
        (HERE / "protocol.sha256").read_text().split() == [digest, "protocol.md"],
        "changed protocol",
    )
    return digest


def source(root):
    stems = {PRIMARY: PRIMARY}
    if any((root / f"{SECONDARY}.{ext}").exists() for ext in ("json", "exit")):
        stems[SECONDARY] = SECONDARY
    versions = (root / "versions.txt").read_bytes()
    require(versions.strip(), "empty package list")
    return shared.pack(
        root,
        stems,
        {"supervised": "worker.sha256"},
        {"versions.txt": sha(versions), "protocol.md": protocol()},
    )


def host(config, digest):
    devices, cpus = config["accelerator"], config["affinity"]
    require(
        len(devices) == 1
        and re.fullmatch(r"NVIDIA A16, [0-9]+(?:\.[0-9]+)+", devices[0])
        and config["workers"] == len(cpus) == len(set(cpus)) == 2
        and all(type(i) is int and i >= 0 for i in cpus)
        and config["machine"] == "x86_64"
        and config["program_sha256"] == config["reference_sha256"] == digest
        and config["cubecl_environments"]
        == dict.fromkeys(SIDES, "q-control-" + digest[:16])
        and "cpu_plan" not in config,
        "different worker, device, CPU allocation or tuning environment",
    )


def check(reports, exits, digest):
    require(
        list(reports) in ([PRIMARY], list(RUNS)) and exits.keys() == reports.keys(),
        "unexpected comparisons",
    )
    first = reports[PRIMARY]
    common = first["execution"].copy()
    common.pop("packed_columns", None)
    host(common, digest)
    require(first["trials"], "empty comparison")
    build = first["trials"][0]["build"]["rust"]
    shared.check_build(build)
    require(
        build["cpu_plan"] is False
        and build["cpu_fast"] is False
        and build["profile_graph"] is True,
        "wrong CUDA build",
    )
    fixtures = {}
    for name, report in reports.items():
        widths, flags = RUNS[name]
        config, trials = report["execution"], report["trials"]
        require(
            config == common | {"packed_columns": dict(zip(SIDES, flags, strict=True))}
            and all(type(v) is bool for v in config["packed_columns"].values())
            and report["rolling"] == dict(zip(SIDES, widths, strict=True))
            and all(type(v) is int for v in report["rolling"].values()),
            "changed configuration or layout",
        )
        shared.check_trials(
            trials,
            exits[name],
            fixtures,
            start=START,
            clock_mhz=None,
            keep_failures=True,
        )
        for t in trials:
            require(set(t["build"]) == set(SIDES), "unexpected build records")
            for side, packed in zip(SIDES, flags, strict=True):
                actual = t["build"][side]
                require(
                    actual == build | {"packed_columns": packed}
                    and all(type(v) is bool for v in actual.values()),
                    "unexpected worker flags",
                )
            for row in t["checks"].values():
                if row["gap"]["scores"]["max_abs"] == 0:
                    require(
                        row["rust"]["quality"] == row["reference"]["quality"]
                        and not row.get("disagreements"),
                        "inconsistent quality",
                    )
    if SECONDARY in reports:
        # The same packed run occupies opposite slots in two independent comparisons.
        for a, b in zip(first["trials"], reports[SECONDARY]["trials"], strict=True):
            require(
                a["reference_loss"] == b["reference_loss"]
                and all(
                    row["rust"] == b["checks"][n]["reference"]
                    for n, row in a["checks"].items()
                ),
                "different packed results on the same fixture",
            )


def restore(data, versions):
    meta, reports = shared.unpack(data)
    hashes = meta["sha256"]
    files = meta["workers"]["supervised"]
    require(
        hashes["protocol.md"] == protocol()
        and hashes["versions.txt"] == sha(versions)
        and "worker.sha256" in hashes
        and {"supervised", "variants.py", "panel.py"} <= files.keys()
        and all(
            re.fullmatch("[a-f0-9]{64}", value)
            for value in (*hashes.values(), *files.values())
        ),
        "different protocol, package list or worker manifest",
    )
    check(reports, meta["exits"], files["supervised"])
    return reports


def clocks(groups):
    def distribution(values):
        counts = Counter(str(n) if n is not None else "missing" for n in values)
        return ", ".join(f"{n} × {count}" for n, count in sorted(counts.items()))

    for key, trials in groups.items():
        for side in SIDES:
            starts, ends = zip(*(t["sm_mhz"][side] for t in trials), strict=True)
            seen = [n for n in (*starts, *ends) if n is not None]
            bounds = f"{min(seen)} to {max(seen)}" if seen else "missing"
            yield [*key, side, bounds, distribution(starts), distribution(ends)]


def quality(groups):
    for key, trials in groups.items():
        for metric in trials[0]["checks"]["33"]["rust"]["quality"]:
            row = [*key, "Accuracy" if metric == "accuracy" else metric.upper()]
            for n in ("33", "129"):
                scores = [
                    [t["checks"][n][s]["quality"][metric] for t in trials]
                    for s in SIDES
                ]
                row.append(" / ".join(f"{statistics.mean(v):.6f}" for v in scores))
            yield row


def failures(reports):
    for name, report in reports.items():
        for t in report["trials"]:
            for step, row in t["checks"].items():
                if row["close"]:
                    continue
                witnesses = {k: v["first"] for k, v in row["gap"].items()}
                for side in SIDES:
                    witnesses[side + " repeat"] = row[side]["repeat"]["first"]
                    witnesses[side + " initial loss"] = row[side].get(
                        "first_loss_mismatch"
                    )
                for field, bad in witnesses.items():
                    if bad is None:
                        continue
                    gap = abs(bad["actual"] - bad["reference"])
                    yield [
                        name,
                        t["case"],
                        t["spec"]["seed"],
                        step,
                        field,
                        bad.get("index", 0),
                        f"{gap:.6g}",
                        f"{ATOL + RTOL * abs(bad['reference']):.6g}",
                    ]


def tables(reports):
    groups = shared.group_cases(reports)
    yield from shared.comparisons(groups, reports)
    yield ""
    yield from table("Control,Case,Worker,Range,Start,End", clocks(groups))
    yield ""
    yield from table("Control,Case,Metric,After 33,After 129", quality(groups))
    issues = list(failures(reports))
    if issues:
        yield ""
        yield from table(
            "Control,Case,Seed,Updates,Field,Index,Absolute Gap,Tolerance", issues
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="verify original reports directly")
    args = cli.parse_args()
    if args.raw:
        data = source(args.raw)
        versions = (args.raw / "versions.txt").read_bytes()
    else:
        data = lzma.decompress((HERE / "runs.jsonl.xz").read_bytes())
        versions = (HERE / "versions.txt").read_bytes()
    reports = restore(data, versions)
    output = "\n".join(tables(reports))
    if not args.raw:
        doc = (HERE / "README.md").read_text()
        require(
            sha(data) in doc and all(t in doc for t in output.split("\n\n")),
            "different archive or tables",
        )
    print(sha(data))
    print(output)


if __name__ == "__main__":
    main()
