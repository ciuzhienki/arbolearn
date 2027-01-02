"""Replay the direct A16 comparison of grouped gradient validation and JAX."""

import argparse
import gzip
import json
import lzma
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from columns import review as columns
from columns.review import CASES, gpu, require, sha, table
from controls.guard import review as rust

ARCHIVE = HERE / "runs.jsonl.gz"
PEER = "4d2e8e256ddf7bad5cfa372501cb52fa148bb6b4dca5fcddbc153fba97dc75fe"


def hashes(data):
    return json.loads(data.partition(b"\n")[0])["hashes"]


def check(reports, baseline, prototype):
    # Compare identities and settings only. Timings never cross panel boundaries.
    digest = prototype["execution"]["program_sha256"]
    require(reports.keys() == gpu.GROUPS, "incomplete panel")
    build = prototype["trials"][0]["build"]["rust"]
    for key, (report, _) in reports.items():
        old = baseline[key][0]
        execution = old["execution"] | {
            "program_sha256": digest,
            "cubecl_environments": {"rust": "q-control-" + digest[:16]},
            "supervised_jax_sha256": PEER,
        }
        require(
            report["execution"] == execution
            and report["spec"] == old["spec"]
            and report["powi"] is False
            and report["pairs"] == 12,
            f"different {key} worker, input, or settings",
        )
        first = old["trials"][0]
        for trial in report["trials"]:
            peer = trial["jax"]
            require(
                trial["fixture"] == first["fixture"]
                and trial["build"] == build == first["build"]
                and all(type(v) is bool for v in trial["build"].values())
                and peer == first["jax"] | {"setup_ns": peer["setup_ns"]}
                and all(
                    type(t) is int and t > 0
                    for t in (trial["rust_setup_ns"], peer["setup_ns"])
                )
                and len(trial["times_ns"]["rust"]) == 31,
                f"different {key} fixture, build, peer, or sample count",
            )


def read(raw=None):
    protocol = sha((HERE / "protocol.md").read_bytes())
    require(
        (HERE / "protocol.sha256").read_text().split() == [protocol, "protocol.md"],
        "changed protocol",
    )
    layouts, archives = columns.read(None, columns.HERE)
    versions = archives["versions.txt"]
    if raw:
        require((raw / "versions.txt").read_bytes() == versions, "changed packages")
    prototype = rust.restore(lzma.decompress(rust.ARCHIVE.read_bytes()))["guard"]
    reports, data = gpu.read_panel(ARCHIVE, raw, create=bool(raw))
    expected = hashes(archives["columns8.jsonl.gz"]) | {
        "supervised": prototype["execution"]["program_sha256"],
        "jax_peer.py": PEER,
    }
    require(hashes(data) == expected, "different worker manifest")
    check(reports, layouts["columns8"], prototype)
    return (
        reports,
        data,
        {
            "protocol.md": protocol,
            "versions.txt": sha(versions),
            "runs.jsonl": sha(data),
        },
    )


def tables(reports):
    rows = [(case, "guard", reports[case + "-group"][0]) for case in CASES]
    yield from table(
        "Case,Mode,P50,P95,Rows per Second,Paired P50,Paired P95,Lower Burn Counts",
        ([case, mode, *gpu.elapsed(r)] for case, mode, r in rows),
    )
    yield ""
    yield from gpu.by_order(rows)
    yield ""
    yield from table(
        "Case,Mode,Setup,First Request,Peak RSS,Device Sample,Clock Range",
        (
            [
                case,
                mode,
                *columns.startup(r),
                gpu.reading(r, "peak_mib"),
                gpu.reading(r, "gpu_resident_mib"),
                columns.clocks(r),
            ]
            for case, mode, r in rows
        ),
    )
    yield ""
    yield from table(
        "Case,Mode,Failed through 33,Failed at 129,Loss Gap,Parameter Gap,Score Gap,CE or RMSE,Accuracy or MAE",
        ([case, mode, *columns.precision(r)] for case, mode, r in rows),
    )
    failed = [
        [case, i, t["order"][0], step]
        for case, _, r in rows
        for i, t in enumerate(r["trials"], 1)
        for step, row in t["checks"].items()
        if not row["close"]
    ]
    if failed:
        yield ""
        yield from table("Case,Pair,First Worker,Failed Step", failed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="compare original reports byte for byte")
    cli.add_argument("--create", action="store_true", help="restore a missing archive")
    cli.add_argument("--readme", action="store_true", help="check tables and digests")
    args = cli.parse_args()
    if args.create and not args.raw:
        cli.error("--create needs --raw")
    reports, data, digests = read(args.raw)
    output = "\n".join(tables(reports))
    if args.readme:
        doc = (HERE / "README.md").read_text()
        require(
            all(h in doc for h in digests.values())
            and all(t in doc for t in output.split("\n\n")),
            "stale tables or digests",
        )
    if args.create and not ARCHIVE.exists():
        with ARCHIVE.open("xb") as out:
            out.write(gzip.compress(data, mtime=0))
    for name, digest in digests.items():
        print(digest, name)
    print(output)
