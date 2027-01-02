"""Replay the public menu screen for the guarded library pair."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MENU = HERE.parent / "menus"
sys.path.insert(0, str(MENU))
import build
import capture
import cases as c
import review

PATCH = c.ROOT / "crates/bench/measurements/menus.patch"
SOURCE = HERE / "source.sha256"
BINARY = HERE / "binaries.json"
LOCK = HERE / "records.sha256"
START = HERE / "started.json"
build.AFTER = "9fb648f941d3edecfa977f1c6f88866ecf2d2347d0a97d34555ced117a919f43"


class Registry:
    """Reuse the published keys and expected outputs without copying them."""

    def __truediv__(self, name):
        public = {"commitments.json", "reveals.json", "checks.tsv"}
        return (MENU if name in public else HERE) / name


def sources():
    # Include the original source lock by reference. Verify all its entries.
    old = MENU / "source.sha256"
    paths = [c.ROOT / line.split("  ")[1] for line in old.read_text().splitlines()]
    c.checked(old, c.w.listing(c.ROOT, paths))
    files = [old, PATCH, BINARY, HERE / "study.py", HERE / "protocol.md"]
    files.extend(
        MENU / f for f in ("reveals.json", "checks.tsv", "cases.tsv", "work.tsv")
    )
    return c.w.listing(c.ROOT, files)


def stage(folder):
    """Apply the shared patch only to a private copy of the original source."""
    c.require(build.IMAGE(c.ROOT) == build.BEFORE, "restore the menu baseline")
    source = folder / build.DEVICE
    shutil.copytree(c.ROOT / build.DEVICE, source)
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1"],
        cwd=folder,
        input=PATCH.read_bytes(),
        check=True,
    )
    c.require(build.IMAGE(folder) == build.AFTER, "guarded library changed")
    return source


def inventory(work):
    # The registered pair reuses the core and control artifacts of the menu run.
    # A clean rebuild has its own build.json and may have different binary hashes.
    local = work / "build.json"
    info = c.load(local if local.exists() else BINARY)
    capture.verify_build(info)
    for pair in c.ORDERS:
        args = (work / f"{pair}.rsp").read_text().splitlines()
        refs = build.OLD["bindings"](args)
        expected = {"arbolearn": info["core"]}
        for name, role in zip(("left", "right"), pair, strict=True):
            expected[name] = info["libraries"][role]
        c.require(
            len(args) == 9
            and {k: build.digest(Path(v)) for k, v in refs.items()} == expected
            and build.digest(work / pair) == info[pair],
            "changed binary or link order",
        )
    return info


# The original collector and reader share one module for paths and identities.
c.HERE, c.sources = Registry(), sources
capture.inventory, build.stage = inventory, stage


def decision(tables):
    # Keep the exact original verdict. Require a gain without repeated solves, too.
    rows = tables["cases.tsv"].splitlines()[1:]
    (item,) = [r for r in rows if r.split()[:2] == [b"su", b"2"]]
    distinct = int(item.split()[-1])
    header, row = tables["decision.tsv"].decode("ascii").splitlines()
    advance = int(row.split()[header.split().index("advance")])
    return f"{header}\tdistinct_low\taccept\n{row}\t{distinct}\t{advance * distinct}\n".encode(
        "ascii"
    )


def audit(records, fresh=False):
    tables = review.review(records, fresh)
    if not fresh:
        c.require(c.load(records / "runtime.json")["host"]["nice"] == 15, "priority")
    for name in ("checks.tsv", "work.tsv"):
        c.checked(MENU / name, tables[name])
    tables["decision.tsv"] = decision(tables)
    return {name: tables[name] for name in ("cases.tsv", "decision.tsv", "runtime.tsv")}


def collect(work, records, fresh):
    if not fresh:
        capture.unused([START, LOCK, records])
        c.require(inventory(work) == c.load(BINARY), "unregistered programs")
        c.require(capture.host()["nice"] == 15, "use nice 15")
        c.dump(START, capture.stamp())
    # Public replay mode leaves the original registration and keys untouched.
    capture.run(work, records, False, None)
    if not fresh:
        with LOCK.open("xb") as out:
            out.write(c.w.listing(records, records.iterdir()))
    return audit(records, fresh)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode",
        choices=("check", "build", "run", "repeat", "review"),
        nargs="?",
        default="review",
    )
    cli.add_argument("--work", type=Path)
    cli.add_argument("--records", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    c.checked(SOURCE, sources())
    work = args.work
    if args.mode != "review":
        c.require(work is not None, "missing --work")
        work = work.resolve()
    if args.mode == "build":
        build.link(work, build.libraries_only(work))
        return
    if args.mode == "check":
        capture.check(work)
        return
    c.require(args.records is not None, "missing --records")
    if args.mode == "review":
        tables = audit(args.records)
    else:
        c.require(args.out is not None and not args.out.exists(), "need a new --out")
        tables = collect(work, args.records, args.mode == "repeat")
    if args.out:
        args.out.mkdir(parents=True)
    for name, data in tables.items():
        if args.out:
            (args.out / name).write_bytes(data)
        else:
            c.checked(HERE / name, data)
    print(tables["decision.tsv"].decode().strip())


if __name__ == "__main__":
    main()
