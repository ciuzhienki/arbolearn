"""Reconstruct the selection, audit four panels, or prepare jobs for a fresh run."""

import argparse
from pathlib import Path

from record import chosen, panel, select
from report import report
from study import (
    BLIND,
    HERE,
    PANELS,
    ROOT,
    check_manifest,
    digest,
    fingerprints,
    job,
    require,
    salts,
    table,
    worlds,
)


def source(path=HERE / "source.sha256"):
    names = [line.split("  ", 1)[1] for line in path.read_text().splitlines()]
    prefix = HERE.relative_to(ROOT)
    required = {
        str(p.relative_to(ROOT)) for p in HERE.iterdir() if p.suffix in {".py", ".rs"}
    } | {
        "Cargo.lock",
        "Cargo.toml",
        "crates/bench/Cargo.toml",
        "crates/envs/Cargo.toml",
        "crates/validation/Cargo.toml",
        str(prefix.parent / "oracle.py"),
        str(prefix.parent / "plan.py"),
        str(prefix / "tools.tsv"),
        str(prefix / "commitments.json"),
        str(prefix / "protocol.md"),
    }
    # Pin the union of Cargo's library dependency lists on both targets.
    library = "".join(n + "\n" for n in sorted(names) if n.startswith("src/"))
    require(
        digest(library.encode())
        == "80165cd1315656b664e3f6fd8a1d4774442fd2a268508daeddb2ba9fd6c08e11",
        "library dependency list",
    )
    require(
        required.issubset(names)
        and len(names) == len(set(names))
        and all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names),
        "missing source",
    )
    check_manifest(ROOT, path)


def complete(folder):
    names = [f"{p}.tsv.gz" for p in PANELS]
    require(
        folder.is_dir() and sorted(f.name for f in folder.iterdir()) == sorted(names),
        "panel set",
    )
    return fingerprints(folder, names)


def replay(folder, keys, stop=None):
    groups = {}
    charges = []
    signatures = {}
    tables = {}
    choices = {}
    for p in PANELS:
        if stop == p:
            break
        data, costs, signature = panel(folder, p, keys, choices)
        if p == "dev":
            choices, tables["development.tsv"] = select(data)
        elif p == "validation":
            choices, tables["validation.tsv"] = select(data, choices)
            tables["selected.tsv"] = chosen(choices)
        else:
            groups[p] = data
        charges.append(
            [
                p,
                *[
                    costs[k]
                    for k in (
                        "initial",
                        "rows",
                        "visits",
                        "slots",
                        "checks",
                        "oracle",
                        "setup",
                        "elapsed",
                        "labels_ns",
                    )
                ],
            ]
        )
        signatures[p] = signature
    if not stop:
        tables.update(report(groups, choices))
        tables["collection.tsv"] = table(
            "panel initial rows visits slots checks oracle_edges setup_ns elapsed_ns labels_ns",
            charges,
        )
    return choices, tables, signatures


def lock(tables, signatures):
    names = ["dev", "validation"]
    signed = {
        "source.sha256": digest((HERE / "source.sha256").read_bytes()),
        "selected.tsv": digest(tables["selected.tsv"].encode()),
    }
    signed.update({f"{n}.decisions": signatures[n] for n in names})
    return "".join(f"{v}  {k}\n" for k, v in signed.items())


def verify(records, keys, fresh=None, output=None):
    actual = complete(records)
    if not output:
        require(actual == (HERE / "records.sha256").read_text(), "archive digest")
    _, tables, signatures = replay(records, keys)
    require(
        lock(tables, signatures) == (HERE / "selection.sha256").read_text(),
        "control lock",
    )
    tables["records.sha256"] = actual
    tables["decisions.tsv"] = table("panel sha256", signatures.items())
    if output:
        output.mkdir(exist_ok=True)
        for name, text in tables.items():
            with (output / name).open("x") as dst:
                dst.write(text)
    else:
        for name, text in tables.items():
            require((HERE / name).read_text() == text, f"mismatch in {name}")
    if fresh:
        complete(fresh)
        _, other, replicated = replay(fresh, keys)
        require(
            signatures == replicated
            and tables["selected.tsv"] == other["selected.tsv"],
            "fresh decision mismatch",
        )
    print("Checked", len(tables), "summaries and", len(signatures), "panels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--source", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--jobs", choices=PANELS)
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--summaries", type=Path)
    mode.add_argument("--fresh", type=Path)
    mode.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if args.source or args.jobs or args.freeze:
        source()
    train = ("dev", "validation")
    if args.jobs or args.freeze:
        stop = args.jobs if args.jobs in train else BLIND[0]
        keys = salts(args.seeds, train[:1] if stop in train else train)
        choices, tables, signatures = replay(args.records, keys, stop)
        if args.freeze:
            args.freeze.mkdir(exist_ok=True)
            for name, text in {
                **tables,
                "selection.sha256": lock(tables, signatures),
            }.items():
                with (args.freeze / name).open("x") as dst:
                    dst.write(text)
        else:
            if args.jobs in BLIND:
                require(
                    lock(tables, signatures) == (HERE / "selection.sha256").read_text(),
                    "blind controls",
                )
                keys = salts(args.seeds, (*train, *BLIND[: BLIND.index(args.jobs) + 1]))
            elif args.jobs == "validation":
                keys = salts(args.seeds, train)
            for case in worlds(args.jobs, keys):
                print(job(args.jobs, case, choices))
        return
    keys = salts(args.seeds)
    if args.repeat:
        complete(args.records)
        _, tables, sigs = replay(args.records, keys)
        require(
            lock(tables, sigs) == (HERE / "selection.sha256").read_text(), "selection"
        )
        require(
            table("panel sha256", sigs.items()) == (HERE / "decisions.tsv").read_text(),
            "repeat",
        )
        print("Reproduced every decision and operation count")
    else:
        verify(args.records, keys, args.fresh, args.summaries)


if __name__ == "__main__":
    main()
