"""Locate real decision changes with the field layouts used by the historical readers."""

import gzip
import hashlib
from collections import Counter
from contextlib import ExitStack

# Full row lengths and zero-based positions of action or reader choices.
CHOICES = {
    "defaults": (b"D", 13, 4),
    "recommend": (b"D", 19, 14),
    "barriers": (b"P", 13, 5),
    "backups": (b"P", 15, 5),
    "siblings": (b"P", 16, 5),
}


def stable(study, line):
    if not line.endswith(b"\n"):
        raise ValueError("truncated row")
    row = line[:-1].split(b"\t")
    tag = row[0]
    decision, width, move = CHOICES[study]
    if tag == decision:
        expected, end = width, {"defaults": 11, "recommend": 15}.get(study, width - 1)
        key = move if study != "recommend" else 4
        if len(row) != expected:
            raise ValueError("wrong decision width")
        return row[:end], row[:key], row[move]

    # The board headers in defaults and recommend end with draw and solve times.
    if study in ("defaults", "recommend"):
        if tag == b"W" and len(row) == 8:
            project = row[:-2]
        elif study == "recommend" and tag == b"B" and len(row) == 8:
            project = row[:-1]
        elif study == "recommend" and tag == b"R" and len(row) == 12:
            project = row[:7] + row[9:]
        elif study == "recommend" and tag == b"P" and len(row) == 6:
            project = row[:-2]
        else:
            raise ValueError("unexpected board or model record")
    elif tag == b"B" and len(row) == 6:
        project = row[:-1]
    elif tag == b"E" and len(row) == 5:
        project = row[:2] + row[3:-1]
    else:
        raise ValueError("unexpected trace record")
    return project, project, None


def compare(study, original, observed):
    names = sorted(p.name for p in original.glob("*.tsv.gz"))
    if not names or sorted(p.name for p in observed.glob("*.tsv.gz")) != names:
        raise ValueError("incomplete or surplus panels")
    total = Counter()
    summaries = [hashlib.sha256(), hashlib.sha256()]
    for name in names:
        for digest in summaries:
            digest.update(name.encode("ascii") + b"\0")
        count = total["decisions"]
        with ExitStack() as files:
            pair = [
                files.enter_context(gzip.open(path / name))
                for path in (original, observed)
            ]
            for n, lines in enumerate(zip(*pair, strict=True), 1):
                (a, x, before), (b, y, after) = (stable(study, line) for line in lines)
                if x != y:
                    raise ValueError(
                        f"input, label, control or job mismatch at {name} line {n}"
                    )
                for digest, row in zip(summaries, (a, b), strict=True):
                    digest.update(b"\t".join(row) + b"\n")
                if before is None:
                    continue
                total["decisions"] += 1
                if a != b:
                    total["changed"] += 1
                    total["choices"] += before != after
                    fields = [
                        str(i)
                        for i, (left, right) in enumerate(zip(a, b, strict=True))
                        if left != right
                    ]
                    print(
                        name,
                        n,
                        b",".join(x).decode(),
                        before.decode(),
                        after.decode(),
                        ",".join(fields),
                        sep="\t",
                    )
        if count == total["decisions"]:
            raise ValueError(f"no decisions in {name}")
    print(
        study,
        total["decisions"],
        total["changed"],
        total["choices"],
        *(d.hexdigest() for d in summaries),
        sep="\t",
    )
    return total
