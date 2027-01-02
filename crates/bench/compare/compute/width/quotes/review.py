"""Generate plans or audit complete quote archives. Run from any directory."""

import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path

from audit import Audit
from diagram import HERE, LAYOUTS, ROOT, UNIT, check, plan
from panels import PANELS, REPEATS, TUNE, jobs, salts, select, trial_masks
from reports import format_row, statistics_tables


def verify_files(path, base):
    seen = set()
    for line in path.read_text().splitlines():
        expected, name = line.split("  ")
        target = base / name
        check(
            name not in seen and target.is_file() and not target.is_symlink(),
            f"missing or duplicate input {name}",
        )
        check(
            hashlib.sha256(target.read_bytes()).hexdigest() == expected,
            f"hash mismatch for {name}",
        )
        seen.add(name)
    check(seen, "empty lock")
    return seen


def selected():
    verify_files(HERE / "selection.sha256", ROOT)
    chosen = {}
    with (HERE / "selected.tsv").open() as fd:
        for r in csv.DictReader(fd, delimiter="\t"):
            if r["stage"] == "validation" and r["finalist"] == "1":
                layout = r["layout"]
                mask = trial_masks(layout)[r["order"], int(r["length"])]
                check(int(r["mask"]) == mask, "bad prefix")
                chosen[layout, r["tolerance"]] = mask
    check(len(chosen) == 4, "missing prefix")
    return chosen


def archive_files(directory, panels):
    check(directory.is_dir(), f"missing quote records at {directory}")
    expected = {p + ".tsv.gz" for p in panels}
    check(
        {x.name for x in directory.iterdir()} == expected
        and all(x.is_file() and not x.is_symlink() for x in directory.iterdir()),
        f"expected exactly {sorted(expected)}",
    )


def read(panel, source, values, chosen, tuning, groups):
    digest = hashlib.sha256()
    draw = 0
    runs = []
    with gzip.open(source, "rt", encoding="ascii") as fd:

        def line(skip=None):
            payload = fd.readline()
            check(payload.endswith("\n"), "truncated panel")
            parts = payload.rstrip("\n").split("\t")
            stable = parts.copy()
            if skip is not None:
                check(int(stable.pop(skip)) > 0, "nonpositive clock")
            digest.update(("\t".join(stable) + "\n").encode("ascii"))
            return parts

        header = line(-1)
        check(len(header) == 2 and header[0] == "P", "cache header")
        for case in jobs(panel, values, chosen):
            meta = line(-1)
            check(
                meta[0] == "G" and "\t".join(meta[1:-1]) == case.job(), "job mismatch"
            )
            draw += int(meta[-1])
            audit = Audit(case)
            for arm in case.order:
                result = audit.verify(line(8), arm)
                runs.append(result)
                if panel not in TUNE:
                    groups[case.layout, case.law, result.method].append(result)
            price = line()
            check(
                price == ["T", *[str(audit.prices[k]) for k in audit.p.order]],
                "acquired fees",
            )
            if panel in TUNE:
                tuning[panel, case.layout].append(audit.prices)
        check(not fd.read(1), "trailing panel record")
    repetitions = 1 if panel in TUNE else 1 + REPEATS
    row = [
        panel,
        len(runs),
        repetitions,
        *[
            repetitions * sum(getattr(x, attr) for x in runs)
            for attr in ("calls", "quotes", "rounds", "waves", "updates")
        ],
        header[-1],
        draw,
        sum(x.ns for x in runs),
    ]
    return digest.hexdigest(), row


def certificates():
    result = []
    for layout in LAYOUTS:
        p = plan(layout)
        result.append(
            [
                layout,
                *p.counts,
                len(p.witness),
                len({k // 4 for k in p.witness}),
                len(p.aux),
                len(p.order),
                min(v[2] for v in p.witness.values()) / UNIT,
                len(p.spans),
                len(p.arcs),
            ]
        )
    return format_row(
        "layout paths distinct retained mandatory sources extra calls minimum_gap suffixes arcs",
        result,
    )


def derive(directory, values, short=False):
    signatures = []
    activity = []
    groups = defaultdict(list)
    tuning = defaultdict(list)
    chosen = None
    for panel in TUNE if short else PANELS:
        digest, cost = read(
            panel, directory / f"{panel}.tsv.gz", values, chosen, tuning, groups
        )
        signatures.append([panel, digest])
        activity.append(cost)
        if panel == "validation":
            chosen, rows, costs = select(tuning)
            selection = format_row(
                "layout tolerance stage order length mask calls cases finalist", rows
            )
            if not short:
                check(
                    chosen == selected()
                    and selection == (HERE / "selected.tsv").read_text(),
                    "winner mismatch",
                )
    if short:
        return {"selected": selection}
    for row in activity:
        row.append(sum(costs[row[0], layout] for layout in LAYOUTS))
    return {
        "decisions": format_row("panel sha256", signatures),
        "work": format_row(
            "panel policies repetitions calls quotes rounds waves updates setup_ns generation_ns timed_ns prefix_replays",
            activity,
        ),
        "certificate": certificates(),
        **statistics_tables(groups),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--jobs", choices=PANELS)
    mode.add_argument("--records", type=Path)
    mode.add_argument("--fresh", type=Path)
    parser.add_argument("--salts", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--derive", type=Path)
    options = parser.parse_args()
    verify_files(HERE / "source.sha256", ROOT)
    values = salts(options.salts)
    if options.jobs:
        chosen = None if options.jobs in TUNE else selected()
        for item in jobs(options.jobs, values, chosen):
            print(item.job())
        return
    directory = options.records or options.fresh
    archive_files(directory, TUNE if options.select else PANELS)
    if options.records and not options.select and not options.derive:
        check(
            verify_files(HERE / "records.sha256", directory)
            == {f"{p}.tsv.gz" for p in PANELS},
            "incomplete archive lock",
        )
    result = derive(directory, values, options.select)
    if options.select:
        print(result["selected"], end="")
        return
    if options.derive:
        options.derive.mkdir()
        for k, content in result.items():
            (options.derive / f"{k}.tsv").write_text(content)
    else:
        for k, content in result.items():
            if options.records or k in ("decisions", "certificate"):
                check((HERE / f"{k}.tsv").read_text() == content, f"changed {k}")
        print(
            "Verified all four quote panels",
            "including archived clocks" if options.records else "with fresh clocks",
        )


if __name__ == "__main__":
    main()
