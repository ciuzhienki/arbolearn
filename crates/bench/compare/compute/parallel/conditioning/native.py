"""Common reader input, reference checks, and clocks for paid replies only."""

import math
import subprocess
from itertools import chain
from pathlib import Path
from statistics import fmean

from order import sequence
from positive import condition

HERE = Path(__file__).resolve().parent
METHODS = (
    "anchor",
    "paired",
    "cyclic",
    "forward",
    "reverse",
    "rotations",
    "set_paired",
    "set_cyclic",
)


def build(path, *, test=False, flags=()):
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-Copt-level=3",
            "-Coverflow-checks=yes",
            *(["--test"] if test else []),
            *flags,
            HERE / "reader.rs",
            "-o",
            path,
        ],
        check=True,
    )


def encode(prior, low, high, rows, paid):
    labels = sorted(paid)
    index = {label: i for i, label in enumerate(labels)}
    fields = [len(labels), sum(prior), low, high]
    fields.extend(prior[i] for i in labels)
    fields.extend(paid[i][0] for i in labels)
    fields.extend(paid[i][1] for i in labels)
    for row in rows:
        fields.append(len(row))
        fields.extend(index[i] for i in row)
    return " ".join(map(str, fields))


def estimates(exe, inputs):
    out = subprocess.check_output([exe], input="\n".join(inputs), text=True)
    for line in out.splitlines():
        values = dict(zip(METHODS, map(float, line.split()), strict=True))
        if not all(abs(x) <= 1 + 1e-11 for x in values.values()):
            raise ValueError("invalid score")
        yield values


def reference(prior, low, high, rows, paid):
    from value import ROOT

    # isort: split
    from bounded import label
    from orbits.windows import cyclic, paired

    if Path(label.__file__).resolve().parents[1] != ROOT:
        raise ValueError("unexpected anchor")
    m = {i: v[0] for i, v in paid.items()}

    def value(law):
        return math.fsum(paid[i][1] * a for i, a in law.items()) / math.fsum(
            law.values()
        )

    result = {}
    for f in (label.anchor, paired, cyclic):
        result[f.__name__] = value(f(prior, low, high, rows, m))
    orders = []
    for j in range(4):
        word = list(chain.from_iterable(rows[j:] + rows[:j]))
        for direction in (word, reversed(word)):
            ids = list(dict.fromkeys(direction))
            orders.append(sequence(prior, low, high, 4, ids, paid)[0])
    result["forward"] = orders[0]
    result["reverse"] = fmean(orders[:2])
    result["rotations"] = fmean(orders)
    if len(m) <= 8:
        exact = value(condition(prior, low, high, 4, m))
        result["set_paired"] = result["set_cyclic"] = exact
    else:
        result["set_paired"] = result["paired"]
        result["set_cyclic"] = result["cyclic"]
    return result


def compare(exe, cases):
    rows, answers = zip(*((encode(*c), reference(*c)) for c in cases), strict=True)
    worst = dict.fromkeys(METHODS, 0.0)
    for got, want in zip(estimates(exe, rows), answers, strict=True):
        for key in METHODS:
            error = abs(got[key] - want[key])
            if not error < 2e-12:
                raise ValueError((key, got[key], want[key]))
            worst[key] = max(worst[key], error)
    return len(answers), worst
