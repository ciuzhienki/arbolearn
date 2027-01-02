"""Register and reproduce a matched data experiment using the controls worker queue."""

import argparse
import secrets
import sys
from pathlib import Path

import judge
from ledger import HERE, ROOT, Data, jobs, panels

sys.path.insert(1, str(HERE.parent / "controls"))
import review as shared
from plan import require

# Keep the original packaging format and substitute the new stream and locked decision rule.
shared.jobs = jobs
shared.Data = Data
shared.selection = judge.selection


def register(records, work, seeds):
    records.mkdir(exist_ok=True, parents=True)
    names = set((work / "rust.txt").read_text().splitlines())
    names.update(("Cargo.toml", "Cargo.lock", "crates/envs/Cargo.toml"))
    for folder, files in [
        (HERE, "protocol.md ledger.py judge.py audit.py build.py test_pooling.py"),
        (HERE.parent / "controls", "run.sh build.py review.py panels.py score.py"),
        (HERE.parent, "measure.py inference.py oracle.py plan.py"),
    ]:
        names.update((folder / f).relative_to(ROOT).as_posix() for f in files.split())
    shared.emit(records / "source.sha256", shared.checks(ROOT, names), True)
    salts = (
        shared.entries(seeds)
        if seeds
        else {p: secrets.token_hex(32) for p in panels.PANELS}
    )
    require(list(salts) == list(panels.PANELS), "salt labels")
    shared.emit(
        records / "seeds.tsv", "".join(f"{p}\t{v}\n" for p, v in salts.items()), True
    )
    shared.emit(
        records / "registration.tsv",
        f"worker\t{shared.digest(work / 'controls')}\n" + shared.commitment(records),
        True,
    )


def audit(records, out=None):
    files = (*shared.BASE, *shared.LOCK, *shared.RAW)
    require({p.name for p in records.iterdir()} == set(files), "record file set")
    create = out is not None
    output = out or HERE
    if create:
        output.mkdir(exist_ok=True, parents=True)
    shared.emit(output / "records.sha256", shared.checks(records, files), create)
    s, dev, val, selected = shared.choose(records, False)
    data = Data()
    for p in ("blind-a", "blind-b"):
        data.panel(records, p, s[p])
    for name, text in judge.summaries(dev, val, data, selected).items():
        shared.emit(output / name, text, create)
    for name in (*shared.BASE, *shared.LOCK):
        shared.emit(output / name, (records / name).read_text(), create)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--out", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--register", action="store_true")
    action.add_argument("--bundle", choices=["tune", "final"])
    action.add_argument("--choose", action="store_true")
    args = parser.parse_args()
    if args.register:
        register(args.records, args.work, args.seeds)
    elif args.bundle:
        shared.bundle(args.records, args.work, args.bundle)
    elif args.choose:
        shared.choose(args.records, True)
    else:
        audit(args.records, args.out)


if __name__ == "__main__":
    main()
