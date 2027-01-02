"""Fit one conditional decision from two exterior development panels."""

import math
import statistics as st
import struct
import time
from collections import defaultdict
from dataclasses import dataclass

import blend as b
from blend import CANDIDATES, DEV, e, require

SPLITS = ("none", "coverage", "q25", "median", "q75")
text = e.data.text


@dataclass(frozen=True)
class Scores:
    coverage: float
    quality: float
    values: tuple


def exterior(policy, table):
    values = [0.0] * 12
    for i in reversed(range(12)):
        r, p = table[3 * i + policy[i]]
        j = i // 2 * 2 + 2
        values[i] = (
            r + 0.95 * ((1 - p) * values[j] + p * values[j + 1]) if i % 6 < 4 else r
        )
    return st.fmean(values)


def forward(policy, table):
    mass = [1.0] * 12
    total = 0.0
    for i, a in enumerate(policy):
        r, p = table[3 * i + a]
        total += r * mass[i]
        if i % 6 < 4:
            j = i + 2 - i % 2
            mass[j] += (1 - p) * 0.95 * mass[i]
            mass[j + 1] += p * 0.95 * mass[i]
    return total / 12


def exterior_panel(folder, name, root, controls, write, clock):
    start = time.perf_counter()
    labels = {}
    offset = sum(
        b.PANELS[p] * 2 * b.LABEL.size
        for p in (*DEV, "validation")[: (*DEV, "validation").index(name)]
    )
    with (folder / "probes.bin").open(
        ("xb" if name == "d1" else "ab") if write else "rb"
    ) as stream:
        if not write:
            stream.seek(offset)
        require(stream.tell() == offset, "unexpected probe offset")
        for task, index, packed, table in b.probes(name, root):
            if write:
                stream.write(packed)
            else:
                require(stream.read(len(packed)) == packed, "changed probe counts")
            labels[task, index] = table
        if not write and name == "validation":
            require(not stream.read(1), "unexpected probe draws")
    clock["probes"] = time.perf_counter() - start
    groups = defaultdict(list)
    start = time.perf_counter()
    scoring = 0.0
    models = 0
    for row in b.read(folder, name, root, controls):
        begin = time.perf_counter()
        fit = row.job.fit
        models += (
            7
            if fit.index == 0 or not row.choices
            else len({CANDIDATES[k][0] for k in row.choices} - {None})
        )
        table = b.m.reindex(labels[fit.task, fit.index], row.job.query, 18)
        values = tuple(exterior(pi, table) for pi in row.policies)
        if fit.index == 0:
            require(
                all(
                    abs(forward(pi, table) - v) < 1e-12
                    for pi, v in zip(row.policies, values, strict=True)
                ),
                "probe return",
            )
        key = (fit.task, row.t) if name in DEV else (fit.task, row.job.view, row.t)
        groups[key].append(Scores(row.coverage, row.quality, values))
        scoring += time.perf_counter() - begin
    clock.update(
        models=models, scoring=scoring, replay=time.perf_counter() - start - scoring
    )
    return groups


def means(rows):
    return tuple(st.fmean(col) for col in zip(*(r.values for r in rows), strict=True))


def winner(values, indices):
    top = max(values[k] for k in indices)
    return next(k for k in indices if top - values[k] <= 1e-10)


def split(kind, rows):
    if not kind:
        k = winner(means(rows), range(len(CANDIDATES)))
        return 0.0, k, k
    feature = 0 if kind == 1 else 1
    if not feature:
        cut = 1.5
    else:
        cut = sorted(r.quality for r in rows)[math.ceil((kind - 1) * len(rows) / 4) - 1]
    groups = ([], [])
    for row in rows:
        groups[int((row.quality if feature else row.coverage) > cut)].append(row)
    if not all(groups):
        return None
    return cut, *(winner(means(group), range(len(CANDIDATES))) for group in groups)


def predict(kind, tree, row):
    cut, left, right = tree
    return right if (row.quality if kind >= 2 else row.coverage) > cut else left


def optimize(first, second):
    rows = first + second
    means_all = means(rows)
    fixed = winner(means_all, range(len(CANDIDATES)))
    table = winner(means_all, range(3))
    neural = winner(means_all, range(3, 10))
    interior = winner(means_all, range(10, len(CANDIDATES)))
    trees, valid = {}, {}
    diagnostics = []
    for j, name in enumerate(SPLITS):
        xy, yx, all_fit = (split(j, batch) for batch in (first, second, rows))
        if not (xy and yx and all_fit):
            diagnostics.append((name,) + ("",) * 12)
            continue
        a = st.fmean(row.values[predict(j, xy, row)] for row in second)
        r = st.fmean(row.values[predict(j, yx, row)] for row in first)
        valid[j] = (a + r) * 0.5
        trees[j] = all_fit
        diagnostics.append((name, *xy, a, *yx, r, *all_fit, valid[j]))
    index = winner(valid, valid)
    cut, lo, hi = trees[index]
    bits = int.from_bytes(struct.pack("<d", cut), "little")
    controls = (
        neural,
        table,
        fixed,
        *trees[1][1:],
        min(index, 2),
        bits,
        lo,
        hi,
        interior,
    )
    return controls, index, diagnostics


def develop(folder, roots, write, clock):
    a, z = (exterior_panel(folder, p, roots[p], {}, write, clock[p]) for p in DEV)
    plans = {}
    start = time.perf_counter()
    scores = [
        ("task", "updates", "id", "neural", "table", "weight", "d1", "d2", "combined")
    ]
    folds = [
        (
            "task",
            "updates",
            "feature",
            "d1_cut",
            "d1_left",
            "d1_right",
            "on_d2",
            "d2_cut",
            "d2_left",
            "d2_right",
            "on_d1",
            "cut",
            "left",
            "right",
            "crossfit",
            "chosen",
        )
    ]
    require(a.keys() == z.keys() and len(a) == 4, "missing development rows")
    for key, left in a.items():
        right = z[key]
        require(
            len(left) == len(right) == 4 * b.PANELS["d1"], "wrong development coverage"
        )
        controls, choice, diagnostics = optimize(left, right)
        plans[key] = controls
        for i, row in enumerate(diagnostics):
            folds.append((*key, *row, int(i == choice)))
        for i, ((n, t, w), p, q, total) in enumerate(
            zip(CANDIDATES, means(left), means(right), means(left + right), strict=True)
        ):
            scores.append(
                (
                    *key,
                    i,
                    b.FIXED[n] if n is not None else "",
                    b.TABLES[t] if t is not None else "",
                    w,
                    p,
                    q,
                    total,
                )
            )
    clock["tuning"] = time.perf_counter() - start
    return plans, {"development.tsv": text(scores), "splits.tsv": text(folds)}


def lock(plans):
    return text(
        [
            (
                "task",
                "updates",
                "neural",
                "table",
                "fixed",
                "under",
                "over",
                "feature",
                "threshold_bits",
                "low",
                "high",
                "interior",
            ),
            *((*key, *values) for key, values in plans.items()),
        ]
    )


def validate(folder, roots, plans, write, clock):
    groups = exterior_panel(
        folder, "validation", roots["validation"], plans, write, clock["validation"]
    )
    require(
        len(groups) == 16
        and all(len(v) == b.PANELS["validation"] for v in groups.values()),
        "incomplete validation",
    )
    return text(
        [(*b.NAMES, *b.POLICIES), *((*k, *means(rows)) for k, rows in groups.items())]
    )
