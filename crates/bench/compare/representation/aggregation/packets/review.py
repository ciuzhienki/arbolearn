"""Check the learned transition panels and compare fresh-tree search schedules."""

import csv
import lzma
import math
import sys
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

STUDY = Path(__file__).resolve().parent
sys.path[:0] = [str(STUDY.parent), str(STUDY.parents[1] / "auxiliary")]

from evidence import checked, estimate, require, run, table
from verify import BLOCKS, TASKS, VIEWS

PANELS = ("confirmation", "holdout")
KEYS = tuple(product(TASKS, BLOCKS, VIEWS, (0, 33), (1, 2, 4)))
COUNTS = ("initial_rows", "initial_batches", "recurrent_rows", "recurrent_batches")
ARRAYS = (
    "predictions",
    "visits",
    "actions",
    "ties",
    "gaps",
    "frequency",
    "occupancy",
    "resets",
    "returns",
    "steps",
)
FIELDS = ("task", "block", "view", "cap", "packet", *COUNTS, *ARRAYS)


def read_run(raw, version, name):
    stem = f"{version}-{name}.csv"
    payload = lzma.decompress(checked(STUDY, stem + ".xz"))
    if raw:
        require(payload == (Path(raw) / stem).read_bytes(), stem)
    data = csv.DictReader(payload.decode("ascii").splitlines())
    require(tuple(data.fieldnames) == FIELDS, "changed evidence columns")
    result = {}
    for key, row in zip(KEYS, data, strict=True):
        task, _, _, cap, packet = key
        require(
            len(row) == len(FIELDS) and list(row.values())[:5] == list(map(str, key)),
            key,
        )
        count = [int(row[k]) for k in COUNTS]
        arrays = {}
        for field in ARRAYS:
            parse = float if field in ("returns", "gaps") else int
            values = list(map(parse, row[field].split()))
            require(len(values) == 32 and all(map(math.isfinite, values)), field)
            arrays[field] = values
        p, n = arrays["predictions"], arrays["visits"]
        require(count[:3] == [32, 1, sum(p)] and 0 < count[3] <= min(sum(p), 128), key)
        require(max(p) <= count[3] * packet, "too few inference calls")
        require(
            all(
                0 < a <= b <= 128
                and (not cap or a <= 32)
                and (b == 128 or (cap and a == 32))
                for a, b in zip(p, n)
            ),
            key,
        )
        require(all(0 <= v < TASKS[task] for v in arrays["actions"]), "invalid action")
        require(min(arrays["gaps"]) >= -1e-9 and set(arrays["ties"]) <= {0, 1}, key)
        require(min(arrays["frequency"]) >= 0 and sum(arrays["frequency"]) == 1024, key)
        require(
            min(arrays["occupancy"]) >= 0
            and sum(arrays["occupancy"]) == sum(arrays["steps"]),
            key,
        )
        require(
            all(0 <= s < 32 and arrays["occupancy"][s] > 0 for s in arrays["resets"]),
            key,
        )
        if task == "cart":
            require(
                arrays["steps"] == arrays["returns"]
                and all(1 <= s <= 500 for s in arrays["steps"]),
                key,
            )
        else:
            require(set(arrays["steps"]) == {200} and max(arrays["returns"]) <= 0, key)
        result[key] = arrays | {"calls": count[3], "raw": row}
    return result


def read(raw=None):
    checked(STUDY, "protocol.md")
    checked(STUDY, "planner.patch")
    records = {}
    for panel in PANELS:
        a, b = [read_run(raw, version, panel) for version in ("original", "fixed")]
        gaps = {}
        for key in KEYS:
            task, block, view, cap, packet = key
            x, y = a[key], b[key]
            if not cap or packet == 1:
                require(x["raw"] == y["raw"], ("changed control", key))
            serial = a[task, block, view, cap, 1]
            for r in (x, y):
                require(
                    all(serial[k] == r[k] for k in ("resets", "frequency")),
                    ("unpaired observations", key),
                )
                for s, (action, gap) in enumerate(zip(r["actions"], r["gaps"])):
                    prior = gaps.setdefault((task, block, view, s, action), gap)
                    require(prior == gap, "changed learned action value")
            if cap and packet > 1:
                records[task, view, packet, panel, block] = serial, x, y
    return records


def batches(data):
    for task, view, k, panel in product(TASKS, VIEWS, (2, 4), PANELS):
        yield (
            (task.title(), view, k, panel.title()),
            [data[task, view, k, panel, i] for i in BLOCKS],
        )


def benefit(blocks):
    return [[z - a for z, a in zip(y["returns"], x["returns"])] for _, x, y in blocks]


def contrasts(data):
    for label, blocks in batches(data):
        differences = benefit(blocks)
        means = [fmean(block) for block in differences]
        values = [delta for block in differences for delta in block]
        if label[-1] == PANELS[0].title():
            signs = set()
        center = fmean(means)
        beyond = abs(center) > 2 * stdev(means) / math.sqrt(len(means))
        signs.add((1 if center > 0 else -1) if beyond else 0)
        screen = "-"
        if label[-1] == PANELS[-1].title():
            screen = "Gain" if signs == {1} else "Loss" if signs == {-1} else "No"
        yield [
            *label,
            estimate(means),
            sum(z > 0 for z in values),
            sum(z < 0 for z in values),
            f"{min(values):+.2f}",
            screen,
        ]


def diagnostics(data):
    def gap(row, field):
        weights = row[field]
        return sum(a * b for a, b in zip(row["gaps"], weights)) / sum(weights)

    for label, blocks in batches(data):

        def numbers(i, blocks=blocks):
            rows = [b[i] for b in blocks]
            disagreements = sum(
                a != b
                for triplet in blocks
                for a, b in zip(triplet[0]["actions"], triplet[i]["actions"])
            )
            return [
                disagreements,
                sum(sum(x["ties"]) for x in rows),
                *(
                    f"{fmean(gap(r, f) for r in rows):.5f}"
                    for f in ("frequency", "occupancy")
                ),
                sum(sum(x["visits"]) for x in rows),
                sum(sum(x["predictions"]) for x in rows),
                sum(x["calls"] for x in rows),
            ]

        yield [*label, *(f"{x} / {y}" for x, y in zip(numbers(1), numbers(2)))]


def tables(data):
    yield table(
        [
            "Task",
            "View",
            "Width",
            "Panel",
            "Return ± SE",
            "Wins",
            "Losses",
            "Worst",
            "Both Panels",
        ],
        contrasts(data),
    )
    yield table(
        [
            "Task",
            "View",
            "Width",
            "Panel",
            "Different",
            "Tied",
            "Fixed Gap",
            "Live Gap",
            "Visits",
            "Predictions",
            "Calls",
        ],
        diagnostics(data),
    )


def write_rows(data, out):
    out.writerow(
        [
            "task",
            "view",
            "width",
            "panel",
            "block",
            "start",
            "reset",
            "serial",
            "original",
            "fixed",
            "change",
        ]
    )
    for label, blocks in batches(data):
        for index, rows in enumerate(blocks):
            for j, (s, x, y) in enumerate(zip(*(r["returns"] for r in rows))):
                out.writerow([*label, index, j, rows[0]["resets"][j], s, x, y, y - x])


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
