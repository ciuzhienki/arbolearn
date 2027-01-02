"""Verify wide CPU derivative replays offline against the strict CPU plan archive."""

import argparse
import json
import lzma
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "plan.jsonl.xz"
SOURCE = HERE.parents[1]
PROBES = SOURCE / "quality/gates"
sys.path[:0] = [str(SOURCE), str(PROBES)]

import check
import verify_backward
import verify_residual
from _audit import numerical
from alpha import review as alpha
from archive import SIDES, line, require, sha

POINTS = ("0", "1", "33", "129")
ARCHIVE = HERE / "replays.jsonl.xz"


def cases():
    _, reports = alpha.read(PANEL)
    for objective in alpha.OBJECTIVES:
        for seed in alpha.SEEDS:
            report, _ = reports[f"{seed}-{objective}-wide-step"]
            a, b = report["trials"]
            require(
                report["execution"]["cpu_plan"]
                and not report["powi"]
                and report["boundary"] == "step"
                and report["spec"]["objective"] == objective
                and report["spec"]["seed"] == seed
                and report["spec"]["shape"] == [128, 32, 128, 8]
                and a["checks"] == b["checks"],
                "different workload or process repeats",
            )
            yield report


def source(report, checks, integer):
    spec = report["spec"]
    return {
        "case": spec["objective"] + ("-wide-powi" if integer else "-wide"),
        "seed": spec["seed"],
        "fixture": report["trials"][0]["fixture"],
        "gap": {n: checks[n]["gap"] for n in POINTS},
        "worker_sha256": {s: sha(line([checks[n][s] for n in POINTS])) for s in SIDES},
    }


def inputs():
    paths = [
        HERE / "protocol.md",
        HERE / "collect.py",
        *(PROBES / name for name in ("probe.py", "backward.py", "residual.py")),
        *(
            SOURCE / name
            for name in ("jax_peer.py", "panel.py", "_fixture.py", "_review.py")
        ),
        SOURCE.parent / "control_jax.py",
        PANEL,
    ]
    return {p.name: sha(p.read_bytes()) for p in paths}


def verify_trial(record, report, integer):
    trial = report["trials"][0]
    require(("checks" in record) == integer, "wrong Adam comparison")
    checks = record.get("checks", trial["checks"])
    if integer:
        require(
            all(checks[n]["rust"] == trial["checks"][n]["rust"] for n in POINTS),
            "different Rust trajectory",
        )
        numerical(
            {
                "reference_loss": trial["reference_loss"],
                "checks": checks,
                "matched": all(checks[n]["close"] for n in POINTS[:-1]),
                "trajectory_match": checks["129"]["close"],
            },
            report["spec"],
            1,
        )
    expected = source(report, checks, integer)
    probe, full = record["probe"], record["full"]
    identity = {k: expected[k] for k in ("case", "seed", "fixture")}
    require(all(probe[k] == v for k, v in identity.items()), "wrong trial")
    require(all(c["first_loss_ok"] for c in checks.values()), "invalid first loss")
    verify_backward.mask_check(probe)
    # The old verifier selects one head by name. Both soft and joint have CE.
    end = checks["129"]
    quality = {s: end[s]["quality"] for s in SIDES}
    baseline = {
        "case": "ce" if "ce" in quality["rust"] else "mse",
        "gap": expected["gap"],
        "quality": {"129": quality},
        "disagreements": end.get("disagreements"),
    }
    check.check_step(probe, baseline, switches=True)
    verify_residual.compare(full | identity, probe, baseline)
    for result in (full, probe.get("perturbed")):
        if result is None:
            continue
        measured = result["quality"]
        require(measured.keys() == quality["rust"].keys(), "different metric set")
        if "rmse" in measured:
            require(0 <= measured["mae"] <= measured["rmse"] < math.inf, "wrong error")
    return checks, probe, full


def verify(data):
    header, *records = map(json.loads, data.splitlines())
    files = header["inputs"]
    require(
        files.keys() == inputs().keys()
        and all(re.fullmatch("[a-f0-9]{64}", h) for h in files.values())
        and files[PANEL.name] == sha(PANEL.read_bytes())
        and files["protocol.md"] == sha((HERE / "protocol.md").read_bytes()),
        "changed archive or protocol",
    )
    ordered = ((report, integer) for report in cases() for integer in (False, True))
    pairs = []
    for item, (report, integer) in zip(records, ordered, strict=True):
        config = report["execution"]
        require(
            header["worker"] == config["program_sha256"]
            and files["jax_peer.py"] == config["supervised_jax_sha256"]
            and files["control_jax.py"] == config["jax_worker_sha256"]
            and header["jax"] == report["trials"][0]["jax"]["jax"],
            "different worker or JAX version",
        )
        result = verify_trial(item, report, integer)
        if integer:
            require(
                pairs[-1][1]["masks_sha256"][0] == result[1]["masks_sha256"][0],
                "Rust masks changed across Adam controls",
            )
        pairs.append(result)
    return pairs


def tables(pairs):
    yield "| Objective | Seed | Powers | First Mask | First Parameter | Bits | Edits | Original | One Flip | Full |"
    yield "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- |"
    for checks, probe, full in pairs:
        objective, _, *integer = probe["case"].split("-")
        cells = [
            f"`{objective}`",
            probe["seed"],
            "Integer" if integer else "Native",
            probe.get("gate", {}).get("step", "-"),
            probe.get("first_param", "-"),
            sum(count for _, count in probe["changes"]),
            sum(count for _, count, _, _ in full["edits"]),
            check.status(checks["129"]["gap"]),
            check.status(probe["perturbed"]["gap"]) if "gate" in probe else "-",
            check.status(full["gap"]),
        ]
        yield "| " + " | ".join(map(str, cells)) + " |"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="check a fresh JSONL replay")
    cli.add_argument("--readme", action="store_true", help="check the published bytes")
    args = cli.parse_args()
    data = args.raw.read_bytes() if args.raw else lzma.decompress(ARCHIVE.read_bytes())
    output = "\n".join(tables(verify(data)))
    if not args.raw or args.readme:
        doc = (HERE / "README.md").read_text()
        require(sha(data) in doc and output in doc, "different replay or results")
        if args.raw:
            require(
                data == lzma.decompress(ARCHIVE.read_bytes()), "different raw bytes"
            )
    print(sha(data))
    print(output)


if __name__ == "__main__":
    main()
