"""Prepare isolated workers, lock the selection, and reproduce all decisions and tables."""

import argparse
import secrets
import tarfile
from hashlib import sha256
from pathlib import Path

from panels import HERE, NAMES, PANELS, ROOT, Data, jobs
from plan import require
from score import outcomes, selection

BASE = ("source.sha256", "seeds.tsv", "registration.tsv")
LOCK = ("selection.tsv", "locked.sha256")
RAW = tuple(f"{p}-{i}.gz" for p in PANELS for i in (0, 1))


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def checks(path, names):
    return "".join(f"{digest(path / name)}  {name}\n" for name in sorted(names))


def emit(path, text, create):
    if create:
        with path.open("x", encoding="ascii") as dst:
            dst.write(text)
    else:
        require(path.read_bytes() == text.encode(), "changed " + path.name)


def entries(path):
    return dict(line.split("\t") for line in path.read_text().splitlines())


def register(records, work, seeds):
    records.mkdir(parents=True, exist_ok=True)
    names = set((work / "rust.txt").read_text().splitlines())
    names.update(("Cargo.toml", "Cargo.lock", "crates/envs/Cargo.toml"))
    for folder, files in [
        (
            HERE,
            "protocol.md run.sh panels.py build.py score.py test_controls.py review.py",
        ),
        (HERE.parent, "measure.py inference.py oracle.py plan.py"),
    ]:
        names.update((folder / f).relative_to(ROOT).as_posix() for f in files.split())
    emit(records / "source.sha256", checks(ROOT, names), True)
    salts = entries(seeds) if seeds else {p: secrets.token_hex(32) for p in PANELS}
    require(list(salts) == list(PANELS), "salt labels")
    emit(records / "seeds.tsv", "".join(f"{p}\t{v}\n" for p, v in salts.items()), True)
    emit(
        records / "registration.tsv",
        f"worker\t{digest(work / 'controls')}\n" + commitment(records),
        True,
    )


def commitment(records):
    s = entries(records / "seeds.tsv")
    require(list(s) == list(PANELS) and len(set(s.values())) == 4, "panels")
    for v in s.values():
        require(len(v) == 64 and bytes.fromhex(v).hex() == v, "salt format")
    keys = [seed for p in PANELS for w in (0, 1) for _, _, seed in jobs(p, s[p], w)]
    require(min(keys) > 2**32 and len(keys) == len(set(keys)), "stream separation")
    return f"source\t{digest(records / 'source.sha256')}\n" + "".join(
        f"{p}\t{sha256(v.encode()).hexdigest()}\n" for p, v in s.items()
    )


def verify(records, work=None):
    names = [
        s.split("  ")[1] for s in (records / "source.sha256").read_text().splitlines()
    ]
    require(
        all(not Path(k).is_absolute() and ".." not in Path(k).parts for k in names),
        "paths",
    )
    emit(records / "source.sha256", checks(ROOT, names), False)
    worker = entries(records / "registration.tsv")["worker"]
    require(len(worker) == 64 and bytes.fromhex(worker).hex() == worker, "worker hash")
    if work:
        require(digest(work / "controls") == worker, "worker changed")
    emit(
        records / "registration.tsv", f"worker\t{worker}\n" + commitment(records), False
    )


def bundle(records, work, stage):
    import shutil

    verify(records, work)
    s = entries(records / "seeds.tsv")
    if stage == "final":
        emit(records / "locked.sha256", lock(records), False)
    files = ["controls", "run.sh"]
    shutil.copyfile(HERE / "run.sh", work / "run.sh")
    for p in tuple(PANELS)[:2] if stage == "tune" else tuple(PANELS)[2:]:
        for w in range(2):
            f = f"{p}-{w}.in"
            (work / f).write_text(
                "".join(f"{t} {j} {k}\n" for t, j, k in jobs(p, s[p], w))
            )
            files.append(f)
    summary = stage + ".sha256"
    (work / summary).write_text(checks(work, files))
    with tarfile.open(work / f"{stage}.tar.gz", "w:gz") as tar:
        for name in [*files, summary]:
            info = tarfile.TarInfo(name)
            info.size = (work / name).stat().st_size
            info.mode = 0o700 if name in ("controls", "run.sh") else 0o600
            with (work / name).open("rb") as src:
                tar.addfile(info, src)


def lock(records):
    return checks(records, (*BASE, *RAW[:4], "selection.tsv"))


def choose(records, create):
    verify(records)
    s = entries(records / "seeds.tsv")
    dev, val = (Data().panel(records, k, s[k]) for k in ("dev", "validation"))
    selected = selection(dev, val)
    emit(
        records / "selection.tsv",
        "".join(f"{k}\t{v}\n" for k, v in selected.items()),
        create,
    )
    emit(records / "locked.sha256", lock(records), create)
    return s, dev, val, selected


def review(records, out):
    files = (*BASE, *LOCK, "transfer.tsv", *RAW)
    require({p.name for p in records.iterdir()} == set(files), "record file set")
    create = out is not None
    output = out or HERE
    if create:
        output.mkdir(exist_ok=True, parents=True)
    emit(output / "records.sha256", checks(records, files), create)
    s, dev, val, selected = choose(records, False)
    marker, partner, sig = (records / "transfer.tsv").read_text().strip().split("\t")
    require(
        marker == "Global" and partner in NAMES and len(bytes.fromhex(sig)) == 32,
        "transfer lock",
    )
    if not create:
        emit(HERE / "transfer.tsv", f"Global\t{partner}\t{sig}\n", False)
    data = Data()
    for p in ("blind-a", "blind-b"):
        data.panel(records, p, s[p])
    for name, text in outcomes(dev, val, data, selected, partner).items():
        emit(output / name, text, create)
    for name in (*BASE, *LOCK, "transfer.tsv"):
        emit(output / name, (records / name).read_text(), create)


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
        bundle(args.records, args.work, args.bundle)
    elif args.choose:
        choose(args.records, True)
    else:
        review(args.records, args.out)


if __name__ == "__main__":
    main()
