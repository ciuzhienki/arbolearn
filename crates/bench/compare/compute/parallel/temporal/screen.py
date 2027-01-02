"""Deterministic comparison of fixed schedules. No simulation or runtime inputs."""

import argparse
import hashlib
from pathlib import Path
from typing import NamedTuple

import oracle
import solver as s
from scoring import (
    DEPTHS,
    RATES,
    STEPS,
    Accuracy,
    Variation,
    Work,
    accuracy,
    cost,
    opportunity,
)

HERE = Path(__file__).resolve().parent
FAMILIES = ("Reset", "Stay", "Flip", "Wait", "Switch")
METHODS = ("Newton", "Jacobi", "Posterior", "Midpoint")


class Entry(NamedTuple):
    family: str
    horizon: int
    inverse: int
    method: str
    steps: int
    initial: int
    shift: Variation
    score: Accuracy
    work: Work

    def passed(self):
        return self.score.qualifies()


def conditions():
    for family in FAMILIES:
        for h in DEPTHS:
            rates = RATES + (4 * h,) if family == "Wait" else RATES
            for inverse in rates:
                yield family, h, inverse


def schedules(h, family):
    for method in METHODS:
        steps = STEPS if method != "Jacobi" else (*range(9), 16)
        yield method, steps, 0
    if family == "Wait":
        yield "Newton", STEPS, 1


def compare(family, h, inverse):
    rows = s.model(family, h)
    penalty = 1 / inverse
    exact = oracle.solve(family, h, inverse)
    serial, suffix = s.induction(rows, penalty)
    change = opportunity(rows, penalty, exact, suffix)

    def record(name, k, initial, report):
        score = accuracy(rows, report, exact)
        return Entry(
            family, h, inverse, name, k, initial, change, score, cost(h, name, k)
        )

    # Reuse the converged difference inputs for the long Jacobi control.
    local = s.solve_rows(rows, suffix, penalty, "Jacobi")
    jac = s.readout(rows, local, suffix, penalty)
    zero = [((0.0, 0.0), (0.0, 0.0))] * h
    yield record("Serial", 0, 0, s.Report(serial, zero, 0.0))
    yield record("Jacobi", h - 1, 0, jac)
    for method, steps, initial in schedules(h, family):
        for k, report in s.snapshots(rows, penalty, method, steps, initial=initial):
            yield record(method, k, initial, report)


def passed_index(entries):
    records = {}
    for e in entries:
        key = e.family, e.horizon, e.inverse, e.method, e.steps, e.initial
        if key in records:
            raise ValueError(f"duplicate {key}")
        records[key] = e
    expected = set()
    for family, h, inverse in conditions():
        for m, ks, x in [
            ("Serial", (0,), 0),
            ("Jacobi", (h - 1,), 0),
            *schedules(h, family),
        ]:
            expected.update((family, h, inverse, m, k, x) for k in ks)
        if not records[family, h, inverse, "Jacobi", h - 1, 0].passed():
            raise ArithmeticError("full Jacobi control failed")
    if expected != records.keys():
        raise ValueError("incomplete comparison")
    return records


def gates(z):
    depths = DEPTHS[-2:]

    def at(f, h, l, m, k):
        return z[f, h, l, m, k, 0]

    def beats_jacobi(f, h, l, k):
        return not any(at(f, h, l, "Jacobi", i).passed() for i in range(k + 1))

    def short(f, h, l, k):
        x = at(f, h, l, "Newton", k)
        return x.passed() and 2 * x.work.stages <= h and x.work.paired_solves <= 9 * h

    def switch(h, l, k):
        e = at("Switch", h, l, "Newton", k)
        if not (
            e.passed()
            and e.work.units() <= 24 * h
            and e.shift.changed
            and beats_jacobi("Switch", h, l, k)
        ):
            return False
        return not any(
            at("Switch", h, l, m, i).passed()
            for m in ("Posterior", "Midpoint")
            for i in STEPS
            if i <= k
        )

    for k in STEPS:
        if k > 8:
            continue
        mechanism = sum(
            all(
                at(f, h, l, "Newton", k).passed() and beats_jacobi(f, h, l, k)
                for h in depths
            )
            for f in ("Stay", "Flip")
            for l in RATES
        )
        families = {
            f
            for f in FAMILIES[:4]
            if sum(all(short(f, h, l, k) for h in depths) for l in RATES) >= 2
        }
        distinct = len({"Persistent" if f in ("Stay", "Flip") else f for f in families})
        potential = k in (4, 8) and len(families) >= 2
        extra = sum(all(switch(h, l, k) for h in depths) for l in RATES)
        yield (
            k,
            mechanism,
            len(families),
            distinct,
            int(potential),
            extra,
            int(potential and extra > 0),
        )


def details(entries):
    yield (
        "family",
        "horizon",
        "inverse",
        "method",
        "k",
        "initial",
        *Variation._fields,
        *Accuracy._fields,
        *Work._fields,
        "units",
        "pass",
    )
    for e in entries:
        yield (*e[:6], *e.shift, *e.score, *e.work, e.work.units(), int(e.passed()))


def summary(z):
    yield (
        "family",
        "horizon",
        "inverse",
        "changed",
        "structural_ties",
        *METHODS,
        "Newton_one",
    )
    for f, h, l in conditions():
        x = z[f, h, l, "Newton", 0, 0]
        values = []
        for m, steps, start in schedules(h, f):
            values.append(
                "".join("+" if z[f, h, l, m, k, start].passed() else "." for k in STEPS)
            )
        if f != "Wait":
            values.append("-")
        yield (f, h, l, x.shift.changed, x.score.structural_ties, *values)


def format_table(rows):
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def evaluate(out):
    entries = [e for key in conditions() for e in compare(*key)]
    z = passed_index(entries)
    results = [
        (
            "updates",
            "mechanism_pairs",
            "families",
            "distinct",
            "potential",
            "switch_penalties",
            "engineering",
        ),
        *gates(z),
    ]
    text = format_table(results)
    if out is None:
        for path, rows in (("gates.tsv", results), ("summary.tsv", summary(z))):
            if (HERE / path).read_text() != format_table(rows):
                raise ValueError(f"changed {path}")
    else:
        out.mkdir()
        for path, rows in (
            ("gates.tsv", results),
            ("summary.tsv", summary(z)),
            ("all.tsv", details(entries)),
        ):
            (out / path).write_text(format_table(rows))
    print(text, end="")


def frozen():
    files = {
        "protocol.md",
        "controls.md",
        "solver.py",
        "oracle.py",
        "interval.py",
        "scoring.py",
        "screen.py",
        "test_oracle.py",
        "test_solver.py",
        "test_screen.py",
        "../factor/reference.py",
    }
    expected = "".join(
        f"{hashlib.sha256((HERE / name).read_bytes()).hexdigest()}  {name}\n"
        for name in sorted(files)
    )
    if (HERE / "source.sha256").read_text() != expected:
        raise ValueError("source mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frozen()
    evaluate(args.out)
