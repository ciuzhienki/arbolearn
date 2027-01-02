"""Verify the source, emit inputs, or reconstruct the paired recommendation screen."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from score import assess, output, select
from trial import (
    HERE,
    PANELS,
    ROOT,
    check_seeds,
    digest,
    jobs,
    keys,
    panel,
    require,
    table,
)


def source(root):
    expected = {}
    for group in ("defaults", "controls"):
        text = (HERE.parent / group / "source.sha256").read_text()
        for item in text.splitlines():
            key, filename = item.split("  ")
            if filename.startswith(
                ("src/", "crates/", "bench/compare/src/")
            ) or filename in ("Cargo.toml", "Cargo.lock", "bench/Cargo.toml"):
                expected[filename] = key
    require(sum(p.startswith("src/") for p in expected) == 292, "production library")
    entries = []
    for name, key in expected.items():
        base = ROOT / "crates" if name.startswith("bench/compare/src/") else root
        require(digest((base / name).read_bytes()) == key, f"library source {name}")
        entries.append((name, key))
    local = (
        "main.rs",
        "trial.py",
        "score.py",
        "review.py",
        "build.py",
        "test_screen.py",
        "commitments.json",
        "tools.tsv",
        "protocol.md",
    )
    shared = (
        "defaults/source.sha256",
        "controls/source.sha256",
        "defaults/main.rs",
        "defaults/records.py",
        "defaults/build.py",
        "defaults/method.rs",
        "controls/dispatch.rs",
        "controls/main.rs",
        "controls/panels.py",
        "defaults/selection.tsv",
        "controls/selection.tsv",
        "src/tasks.rs",
        "endgame/endgame.rs",
        "endgame/oracle.rs",
        "oracle.py",
        "plan.py",
    )
    for path in [*(HERE / x for x in local), *(HERE.parent / x for x in shared)]:
        entries.append((str(path.relative_to(ROOT)), digest(path.read_bytes())))
    return "".join(f"{value}  {name}\n" for name, value in sorted(entries))


def check(name, text):
    require((HERE / name).read_bytes() == text.encode("ascii"), f"difference in {name}")


def emit(files, dest):
    if dest:
        dest.mkdir(exist_ok=True, parents=True)
    for name, text in files.items():
        if dest:
            with (dest / name).open("x") as f:
                f.write(text)
        else:
            check(name, text)


def evidence(path, only_dev):
    names = PANELS[:1] if only_dev else PANELS
    items = [path / f"{p}.tsv.gz" for p in names]
    for item in items:
        if not item.is_file():
            raise FileNotFoundError(f"missing recommendation panel {item}")
    if not only_dev:
        require(set(path.iterdir()) == set(items), "extra files in panel directory")
    return "".join(f"{digest(item.read_bytes())}  {item.name}\n" for item in items)


def selection(winner, identity, compressed):
    lock = digest((HERE / "source.sha256").read_bytes())
    return table(
        "reader decisions development_file source",
        [(winner, identity, compressed.split()[0], lock)],
    )


def compute(folder, salts, solver, select_only=False, fresh=False):
    data = {}
    identities = []
    costs = []
    boards = set()
    for name in PANELS:
        rows, ledger, key, worlds = panel(folder, name, salts[name], solver)
        require(worlds.isdisjoint(boards), "overlap across panels")
        boards.update(worlds)
        identities.append((name, key))
        if fresh:
            continue
        data[name] = assess(rows)
        if name == PANELS[0]:
            winner = select(data[name][0])
            proof = selection(winner, key, evidence(folder, True))
            if select_only:
                return {"selection.tsv": proof}
            check("selection.tsv", proof)
        for task, c in ledger.items():
            costs.append((name, task, c))
    signatures = table("panel decisions", identities)
    if fresh:
        check("decisions.tsv", signatures)
        return {}
    files = output(data, winner)
    files["decisions.tsv"] = signatures
    labels = sorted(set().union(*(c.keys() for _, _, c in costs)))
    files["ledger.tsv"] = table(
        "panel task " + " ".join(labels),
        [(p, t, *(c[key] for key in labels)) for p, t, c in costs],
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true", required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--work", type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--records", type=Path)
    stage.add_argument("--fresh", type=Path)
    stage.add_argument("--jobs", choices=PANELS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select", type=Path)
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (args.select or args.out) and not args.records:
        parser.error("writing tables requires --records")
    check("source.sha256", source(args.root))
    salts = keys(args.seeds)
    check_seeds(salts)
    if args.jobs:
        for task, _, seeds in jobs(args.jobs, salts[args.jobs]):
            print(task, *seeds)
        return
    folder = args.records or args.fresh
    hashes = evidence(folder, bool(args.select))
    if args.records and not args.select:
        check("records.sha256", hashes)
    if args.work:
        args.work.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.work) as tmp:
        subprocess.run(
            [
                sys.executable,
                "-BS",
                HERE.parent / "defaults/build.py",
                "--oracle",
                "--work",
                tmp,
            ],
            check=True,
        )
        files = compute(
            folder, salts, Path(tmp) / "oracle", bool(args.select), bool(args.fresh)
        )
    emit(files, args.select or args.out)
    if args.fresh:
        print("All replay decisions and exact scores agree without clocks")
    elif args.select:
        print("Development selection written without reading validation")
    else:
        print("Both panels checked,", len(files), "paired result tables")


if __name__ == "__main__":
    main()
