# usage: python3 -BS mechanism.py --records DIR
"""Decompose the two observed policy changes after running the main review."""

import argparse
import csv
import hashlib
import lzma
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
BANDS = {2: "rare", 3: "delayed", 4: "middle", 5: "triangle"}
COLUMNS = "range rule tasks extended interrupt retain decision_return fit_return both_return interaction_return decision_any fit_any both_any interaction_any"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def masks(observations, t):
    def statistic(pair):
        h, n = pair
        return (h - t * n) ** 2 / (n * t * (1 - t)) if n else -1

    scores = list(map(statistic, observations))
    chosen = sorted(range(6), key=scores.__getitem__)[:3]
    return sum(1 << j for j in chosen), sum(1 << j for j in chosen if scores[j] <= 1)


def changes(t, counts, data, paid):
    if not paid:
        return (0, 0, 0, *([0.0] * 8))
    pair = [h > n * t or not n for h, n in counts]
    before, after = pair
    out = [1, int(after and not before), int(before and not after)]
    for metric in (0, 1):
        a, b, c, d = (
            data[j, k][metric]
            for j, k in ((0, before), (0, after), (1, before), (1, after))
        )
        out.extend((b - a, c - a, d - a, d - b - c + a))
    return tuple(out)


def panel(path, t, totals):
    seen = 0
    hsh = hashlib.sha256()
    position = 6
    with lzma.open(path) as src:
        for raw in src:
            hsh.update(raw)
            if raw.startswith(b"pool,"):
                require(position == 6, "incomplete pool")
                fields = raw.decode().split(",")
                require(int(fields[1]) == seen, "pool order")
                seen += 1
                announced = [tuple(map(int, x.split(":"))) for x in fields[2:]]
                offer = masks(announced, t)
                slot = -1
                position = 0
            elif raw.startswith(b"plan,"):
                _, num, q, s, _, _ = raw.split(b",")
                require(
                    Fraction(int(num), 64) == t and (int(q), int(s)) == offer,
                    "different schedule",
                )
            elif raw.startswith(b"case,"):
                slot = (slot + 1) % 4
                if slot == 0:
                    band = int(raw.split(b",")[2])
                    counts = []
                    data = {}
            elif slot < 2 and raw.startswith(b"evidence,"):
                trace = raw.rsplit(b",", 1)[1].strip()
                n = trace.count(b"/")
                h = trace.count(b"1/")
                if not slot:
                    require(
                        (h, n) == announced[position], "different first-round evidence"
                    )
                else:
                    h += counts[0][0]
                    n += counts[0][1]
                counts.append((h, n))
            elif slot < 2 and raw.startswith((b"policy,Suffix,", b"policy,Interrupt,")):
                _, key, _, r, _, p, _ = raw.split(b",", 6)
                stop = key == b"Interrupt"
                data[slot, stop] = (float(r), float(p))
                if slot == 1 and stop:
                    for name, mask in zip(("Quota", "Stop"), offer, strict=True):
                        values = changes(t, counts, data, mask & (1 << position))
                        totals[BANDS[band], name].append(values)
                        if band != 5:
                            totals["equal", name].append(values)
                    position += 1
    require(seen == 2304 and position == 6, "panel size")
    return hsh.hexdigest()


def read_tsv(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def report(folder, repeat=False):
    require(
        (HERE / "selection.sha256").read_text()
        == digest(HERE / "selection.tsv") + "  selection.tsv\n",
        "changed threshold",
    )
    picks = [
        r
        for r in read_tsv("selection.tsv")
        if r["method"] == "Quota" and r["chosen"] == "1"
    ]
    require(len(picks) == 1, "wrong threshold")
    threshold = Fraction(int(picks[0]["value"]), 64)
    audit = {
        (x["range"], x["left"]): x
        for x in read_tsv("effects.tsv")
        if x["right"] == "First"
    }
    totals = defaultdict(list)
    hashes = {
        n: h
        for h, n in (
            z.split() for z in (HERE / "records.sha256").read_text().splitlines()
        )
    }
    require(
        len(hashes) == 8 and set(hashes) == {p.name for p in folder.iterdir()},
        "missing records",
    )
    if not repeat:
        for name, expected in hashes.items():
            require(digest(folder / name) == expected, "archive mismatch")
    checks = {x["panel"]: x["csv_sha256"] for x in read_tsv("costs.tsv")}
    for name in ("blind1", "blind2"):
        require(
            panel(folder / f"{name}.csv.xz", threshold, totals) == checks[name],
            "changed blind inputs",
        )
    rows = [COLUMNS.replace(" ", "\t")]
    for (band, name), v in sorted(totals.items()):
        require(
            len(v) == {"equal": 24576, "triangle": 3072}.get(band, 8192), "task count"
        )
        cols = list(zip(*v, strict=True))
        a, b, c = map(sum, cols[:3])
        d = list(map(fmean, cols[3:]))
        prior = audit[band, name]
        for j, k in ((2, "gain"), (6, "fall_change")):
            require(abs(d[j] - float(prior[k])) < 1e-9, "different deployed effect")
            require(abs(d[j] - d[j - 2] - d[j - 1] - d[j + 1]) < 1e-12, "interaction")
        rows.append(
            "\t".join(map(str, [band, name, len(v), a, b, c, *(f"{z:.9f}" for z in d)]))
        )
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="allow fresh timing records after fresh review",
    )
    args = parser.parse_args()
    result = report(args.records, args.repeat)
    if args.export:
        with args.export.open("x") as out:
            out.write(result)
    else:
        require(
            result == (HERE / "mechanism.tsv").read_text(), "different decomposition"
        )
        print("Verified first-round decisions, both updates, and all combined effects.")
