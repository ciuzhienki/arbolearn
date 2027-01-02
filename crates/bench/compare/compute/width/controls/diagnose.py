"""Audit the companion selection and describe aliases separately from the frozen tests."""

import argparse
import math
from pathlib import Path

import forecast
import panels
import review
import score
from measure import render
from plan import require


def companion(records, path, expected, bind):
    token = review.digest(path)
    if bind:
        require(expected and token == expected, "companion digest")
    choices = [
        s.split("\t")[1]
        for s in path.read_text().splitlines()
        if s.startswith("Global\t")
    ]
    require(len(choices) == 1 and choices[0] in panels.NAMES, "companion selection")
    review.emit(records / "transfer.tsv", f"Global\t{choices[0]}\t{token}\n", bind)
    return choices[0]


def locate(offset):
    """Even jobs preceded odd jobs within each 128 pool panel."""
    panel, index = divmod(offset, 128)
    worker, slot = divmod(index, 64)
    return ("blind-a", "blind-b")[panel], 2 * slot + worker


def sensitivity(dev, val):
    def pick(cells):
        canon = {}
        for name in panels.NAMES:
            canon.setdefault(
                tuple(panels.aliases(t, b)[name] for t, b, _ in cells), name
            )

        def rank(data, name):
            cost = 0
            scores = []
            for cell in cells:
                metric = data.get(cell, name)
                cost += metric.rows
                span = math.fsum(data.span[cell[0]])
                total = math.fsum(d for d in metric.losses if d > panels.EPS)
                scores.append(total / span if span else 0)
            return round(math.fsum(scores) / len(scores), 9), name != "T16", cost, name

        shortlist = sorted(canon.values(), key=lambda name: rank(dev, name))[:4]
        return min([*shortlist, "T16"], key=lambda name: rank(val, name))

    result = {"Global": pick(panels.CELLS)}
    for t in panels.WIDTH:
        result["Omit-" + t] = pick([c for c in panels.CELLS if c[0] != t])
    for c in panels.CELLS:
        result[score.key(c)] = pick([c])
    return result


def status(data, c, code, ref, rounded):
    a, b = data.get(c, code), data.get(c, ref)
    if a is b:
        return "same"
    if rounded:
        from copy import deepcopy

        x = panels.Data()
        # Preserve action and work records. Only remove tiny paired differences.
        for name, source in ((code, a), (ref, b)):
            x.stats[c, panels.aliases(*c[:2])[name]] = deepcopy(source)
        first = x.get(c, code)
        for j, d in enumerate(b.losses):
            if abs(first.losses[j] - d) <= panels.EPS:
                first.losses[j] = d
        data = x
    row = score.contrast(data, c, code, ref, True)
    point, passed, improved = row[-3:]
    if not point:
        return "outside"
    if row[-6] == "-":
        return "constant"
    if not passed:
        return "point"
    return "better" if improved else "pass"


def together(labels):
    if "outside" in labels:
        return "outside"
    if set(labels) == {"same"}:
        return "same"
    if any(s in labels for s in ("constant", "point")):
        return "point"
    return "better" if set(labels) == {"better"} else "pass"


def detail(data, selected):
    common = selected["Global"]
    for c in panels.CELLS:
        t, b, _ = c
        controls = ("T16", selected[score.key(c)])
        groups = {}
        for name in sorted(set(panels.aliases(t, b).values())):
            actions = bytes(data.get(c, name).actions)
            groups.setdefault(actions, []).append(name)
        matched = groups[bytes(data.get(c, common).actions)]
        raw = [status(data, c, common, k, False) for k in controls]
        rounded = [status(data, c, common, k, True) for k in controls]
        yield (
            *c,
            len(set(panels.aliases(t, b).values())),
            len(groups),
            ",".join(matched),
            controls[1],
            *raw,
            together(raw),
            *rounded,
            together(rounded),
        )


def cases(data, selected):
    code = selected["Global"]
    for cell in panels.CELLS:
        a = data.get(cell, code)
        for tag, ref in (("play", "T16"), ("local", selected[score.key(cell)])):
            b = data.get(cell, ref)
            delta = [x - y for x, y in zip(a.losses, b.losses, strict=True)]
            j = max(range(len(delta)), key=delta.__getitem__)
            panel, index = locate(j // 8)
            changes = sum(u != v for u, v in zip(a.actions, b.actions, strict=True))
            yield (
                *cell,
                tag,
                code,
                ref,
                changes,
                sum(0 < abs(v) <= panels.EPS for v in delta),
                panel,
                index,
                j % 8,
                a.actions[j],
                b.actions[j],
                delta[j],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--other", type=Path, required=True)
    p.add_argument("--bind", metavar="SHA256")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    path = args.records
    companion(path, args.other, args.bind, args.bind is not None)
    if args.bind is not None:
        return
    names = (*review.BASE, *review.LOCK, "transfer.tsv", *review.RAW)
    require({f.name for f in path.iterdir()} == set(names), "archive contents")
    output = args.out or panels.HERE
    review.emit(output / "records.sha256", review.checks(path, names), False)
    salts, dev, val, selected = review.choose(path, False)
    coarse = sensitivity(dev, val)
    data = panels.Data()
    for k in ("blind-a", "blind-b"):
        data.panel(path, k, salts[k])
    tables = {
        "forecast.tsv": forecast.table(path, data),
        "rounded.tsv": render(
            "setting original rounded", ((k, v, coarse[k]) for k, v in selected.items())
        ),
        "status.tsv": render(
            "task visits prior configs distinct matches local play against_local joint rounded_play rounded_local rounded_joint",
            detail(data, selected),
        ),
        "cases.tsv": render(
            "task visits prior pair rule control changed tiny panel index slot action other delta",
            cases(data, selected),
        ),
    }
    for name, result in tables.items():
        review.emit(output / name, result, args.out is not None)


if __name__ == "__main__":
    main()
