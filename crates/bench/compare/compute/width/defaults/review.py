"""Recheck the original measurements or a new deterministic run."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from build import oracle
from guard import PARTNER, duplicates, seal
from records import HERE, SHORT, TEST, TRAIN, digest, panel, require, salts, table
from report import summary
from stage import training, write

PANELS = TRAIN + TEST


def lock():
    files = (
        "source.sha256",
        "selection.sha256",
        "blind.sha256",
        "guard.py",
        "bounds.py",
        "report.py",
        "review.py",
        "test_review.py",
        "seeds.json",
        "records.sha256",
    )
    return "".join(f"{digest((HERE / n).read_bytes())}  {n}\n" for n in files)


def check(tables):
    for name, value in tables.items():
        require((HERE / name).read_bytes() == value.encode("ascii"), f"mismatch {name}")


def inputs(folder, original):
    paths = [folder / f"{p}.tsv.gz" for p in PANELS]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing panel {path}")
    require(set(folder.iterdir()) == set(paths), "extra files in panel directory")
    if original:
        text = "".join(f"{digest(p.read_bytes())}  {p.name}\n" for p in paths)
        check({"records.sha256": text})


def ledger(groups):
    data = []
    for p, rows in groups.items():
        for part, arm in (("grid", rows[:SHORT]), ("extension", rows[SHORT:])):
            for rule in ("Search", "Z", "F"):
                x = [
                    (b, play)
                    for row in arm
                    for (_, b, code), play in row.decisions.items()
                    if (code if code in ("Z", "F") else "Search") == rule
                ]
                if not x:
                    continue
                data.append(
                    (
                        p,
                        part,
                        rule,
                        len(arm),
                        len(x),
                        sum(b for b, _ in x),
                        *(
                            sum(getattr(y, k) for _, y in x)
                            for k in (
                                "visits",
                                "rows",
                                "steps",
                                "extra",
                                "menu_ns",
                                "ns",
                            )
                        ),
                        sum(y.rows for _, y in x) if rule == "Search" else 0,
                    )
                )
    return table(
        "panel part family boards plans cap visits rows steps extra menu_ns ns calls",
        data,
    )


def collect(folder, work, partner, original, prefix):
    inputs(folder, original)
    check({"analysis.sha256": lock()})
    files, plans, active, tail = seal(partner)
    check(files)
    keys = salts(HERE / "seeds.json", PANELS)
    oracle(work)
    groups, signatures, records, charges = {}, {}, [], []
    for p in PANELS:
        rows, costs, sig, head = panel(
            folder, p, keys[p], tail if p in TEST else None, work / "oracle", prefix
        )
        signatures[p] = sig
        groups[p] = rows
        records.append((p, sig, head))
        charges.append(
            (
                p,
                len(rows),
                sum(len(r.labels) for r in rows),
                costs["draw"],
                costs["solve"],
                costs["plans"],
                costs["time"],
            )
        )
    if prefix:
        ref = (HERE / "decisions.tsv").read_text().splitlines()[1:]
        expected = [(p, h, h) for p, _, h in (s.split() for s in ref)]
        require(records == expected, "32-board replay mismatch")
        return {}
    _, first = training(groups, signatures)
    if not original:
        # Fresh host clocks cannot alter the original extension.
        first.pop("screen.tsv")
        first.pop("selection.sha256")
    check(first)
    decisions = table("panel decisions first32", records)
    overlap, fresh = duplicates(groups, keys)
    if not original:
        check({"decisions.tsv": decisions, "overlap.tsv": overlap})
        return {}
    result = summary(groups, plans, active, fresh)
    result["ledger.tsv"] = ledger(groups)
    result["work.tsv"] = table(
        "panel boards labels draw_ns solve_ns plans decision_ns", charges
    )
    result["decisions.tsv"] = decisions
    result["overlap.tsv"] = overlap
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--records", type=Path, help="original four-panel archive")
    mode.add_argument("--fresh", type=Path, help="all panels with fresh clocks")
    mode.add_argument("--prefix", type=Path, help="first 32 boards per panel")
    parser.add_argument("--source", action="store_true", required=True)
    parser.add_argument("--work", type=Path, help="temporary build parent")
    parser.add_argument("--partner", type=Path, default=PARTNER)
    parser.add_argument("--out", type=Path, help="write the archive tables")
    args = parser.parse_args()
    if args.out and not args.records:
        parser.error("--out requires --records")
    if args.work:
        args.work.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.work) as t:
        data = collect(
            args.records or args.fresh or args.prefix,
            Path(t),
            args.partner,
            bool(args.records),
            bool(args.prefix),
        )
    if args.out:
        write(args.out, data)
    else:
        check(data)
    if args.records:
        print(f"All four original panels and exact scores checked, {len(data)} tables")
    else:
        which = "32 boards per panel" if args.prefix else "all boards"
        print(f"New decision and score check passed on {which}, clocks excluded")


if __name__ == "__main__":
    main()
