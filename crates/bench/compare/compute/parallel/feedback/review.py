"""Verify every scheduled fit, reconstruct selections, and export paired results."""
# usage: python3 -BS review.py PANELS OUTPUT

import argparse
import csv
import gzip
import hashlib
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import schedule as s


def read(root, panel, kind):
    folder = root / panel
    key = s.read_key(panel, folder / "key")
    settings = s.rates(root, panel)
    digest = hashlib.sha256()
    with gzip.open(folder / (kind + ".tsv.gz"), "rt") as f:
        header = next(f).strip().split("\t")
        s.check(header == s.HEADER[kind].split(), "columns")
        for job in s.jobs(panel, key, kind, settings):
            n = len(job[-1]) * (len(s.STEPS) if kind == "fit" else 1)
            rows = [f.readline().rstrip("\n") for _ in range(n)]
            s.verify(kind, job, rows)
            for line in rows:
                item = dict(zip(header, line.split("\t"), strict=True))
                item.pop("ns", None)
                digest.update(("\t".join(item.values()) + "\n").encode("ascii"))
                yield item
        s.check(f.readline() == "", "extra trial")
    print(panel, kind, digest.hexdigest())


def strongest(path):
    result = {}
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["control"] == "1":
                task = row["task"]
                s.check(task not in result, "extra control")
                result[task] = row["method"]
    s.check(result.keys() == set(s.CASES), "missing control")
    return result


def bounds(delta):
    n = len(delta)
    s.check(n == 48, "need all worlds")
    cumulative = sum(math.comb(n, i) for i in range(13))
    s.check(2 * cumulative * 42 * 20 <= 2**n, "confidence level")
    ordered = sorted(delta)
    return ordered[12], median(ordered), ordered[-13]


def summarize(rows, method, control, label):
    changes = []
    before = []
    after = []
    losses = 0
    for pair in rows:
        b, a = pair[control], pair[method]
        before.append(b)
        after.append(a)
        changes.append(0.5 * b - a if label else b - a - max(1e-8, 0.05 * b))
        losses += int(a - b > max(1e-8, 0.10 * b))
    lo, mid, hi = bounds(changes)
    return (
        fmean(before),
        fmean(after),
        lo,
        mid,
        hi,
        losses,
        max(a - b for a, b in zip(after, before, strict=True)),
        int(lo > 0),
    )


def export(output, name, header, rows):
    with (output / (name + ".tsv")).open("x") as f:
        print(*header.split(), sep="\t", file=f)
        for row in rows:
            print(*row, sep="\t", file=f)


def panel_rows(root, panel):
    observed = defaultdict(dict)
    info = defaultdict(lambda: defaultdict(list))
    for kind in ("fit", "risk"):
        for row in read(root, panel, kind):
            if panel in ("dev", "validation"):
                continue
            task = row["task"]
            method = row["method"]
            world = int(row["seed"])
            point = int(row["step"]) if kind == "fit" else float(row["power"])
            if (kind, point) in (("fit", 512), ("risk", 0.9)):
                observed[task, kind, world][method] = float(
                    row["kl" if kind == "fit" else "error"]
                )
            key = task, method, kind, point
            for field in (
                "paid",
                "unique",
                "kl",
                "tv",
                "gap",
                "agree",
                "regret",
                "changed",
                "projected",
                "clipped",
                "error",
                "variance",
                "signal",
                "negative",
                "frequency",
                "p99",
                "maximum",
            ):
                if field in row:
                    info[key][field].append(float(row[field]))
    return observed, info


def review(root, output):
    output.mkdir(parents=True)
    receipts = {(root / panel / "receipt").read_text() for panel in s.PANELS}
    s.check(len(receipts) == 1, "different binaries or sources")
    for panel in s.PANELS[:2]:
        panel_rows(root, panel)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            # Keep input raw files read-only. Regenerate only the small selection.
            (directory / "fit.tsv.gz").write_bytes(
                (root / panel / "fit.tsv.gz").read_bytes()
            )
            s.select(directory, panel)
            s.check(
                (directory / "selected.tsv").read_bytes()
                == (root / panel / "selected.tsv").read_bytes(),
                "wrong selection",
            )
    controls = strongest(root / "validation/selected.tsv")
    results = []
    detail = []
    decisions = defaultdict(list)
    for panel in s.PANELS[2:]:
        observed, info = panel_rows(root, panel)
        for task in s.CASES:
            for label, m in (
                ("risk", "budget"),
                ("train", "budget"),
                ("selected", controls[task]),
            ):
                kind = "risk" if label == "risk" else "fit"
                rows = [
                    v for (t, k, _), v in observed.items() if (t, k) == (task, kind)
                ]
                stats = summarize(rows, "pairs", m, kind == "risk")
                results.append((panel, task, label, m, *stats))
                decisions[task, label].append(stats[-1])
        for (case, m, kind, point), columns in sorted(info.items()):
            for field, values in columns.items():
                s.check(len(values) == 48, "incomplete task")
                detail.append(
                    (
                        panel,
                        case,
                        m,
                        kind,
                        point,
                        field,
                        fmean(values),
                        median(values),
                        min(values),
                        max(values),
                    )
                )
    for task in s.CASES:
        print(
            task,
            controls[task],
            *(sum(decisions[task, key]) == 2 for key in ("risk", "train", "selected")),
            sep="\t",
        )
    export(
        output,
        "comparisons",
        "panel task endpoint control baseline proposed lower median upper severe worst_increase pass",
        results,
    )
    export(
        output,
        "results",
        "panel task method kind point metric mean median minimum maximum",
        detail,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.panels, args.output)
