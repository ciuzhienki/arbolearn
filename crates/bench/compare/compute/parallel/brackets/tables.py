"""Keep the registered outcome and compute the stronger schedule comparisons."""

import hashlib
from pathlib import Path

from bounds import HERE, SOURCE, compare, deadlines, first, schedules

LONG = first.DEPTHS[-2:]
RATES = first.RATES
SCANS = ("Newton", "Posterior", "Midpoint")
SHORT = (4, 8)


def expected(extra):
    for family, h, rate in first.conditions():
        yield family, h, rate, "Serial", 0, 0
        yield family, h, rate, "Jacobi", h - 1, 0
        for method, counts, initial in extra(h, family):
            for k in sorted(counts):
                yield family, h, rate, method, k, initial


def collect():
    result = {}
    for case in first.conditions():
        for item in compare(*case):
            key = item.revised[:6]
            if key in result or item.original[:6] != key:
                raise ValueError("inconsistent key")
            result[key] = item
    if result.keys() != set(expected(schedules)):
        raise ValueError("missing or extra schedules")
    return result


def check_original(result):
    keys = list(expected(first.schedules))
    old = first.passed_index([result[key].original for key in keys])
    if first.format_table(first.summary(old)) != (SOURCE / "summary.tsv").read_text():
        raise ValueError("original decision changed")
    path = SOURCE / "gates.tsv"
    if first.format_table(first.gates(old)) != path.read_text().split("\n", 1)[1]:
        raise ValueError("original gates changed")
    return old, first.passed_index([result[key].revised for key in keys])


def potential(index, method, k):
    names = set()
    for family in first.FAMILIES[:4]:
        qualifies = 0
        for rate in RATES:
            entries = [index[family, h, rate, method, k, 0] for h in LONG]
            if all(
                x.passed()
                and x.work.stages * 2 <= x.horizon
                and x.work.paired_solves <= 9 * x.horizon
                for x in entries
            ):
                qualifies += 1
        if qualifies >= 2:
            names.add(family)
    kinds = {"Stay" if f == "Flip" else f for f in names}
    return len(names), len(kinds)


def first_pass(results, case, method, start, ks):
    for k in sorted(ks):
        if results[*case, method, k, start].revised.passed():
            return k
    return -1


def rivals(results, case, k):
    work, stages = deadlines(case[1], k)
    counts = range(k + 1)
    return (
        first_pass(results, case, "Posterior", 0, counts),
        first_pass(results, case, "Midpoint", 0, counts),
        first_pass(results, case, "Jacobi", 0, range(work + 1)),
        first_pass(results, case, "Jacobi", 0, range(stages + 1)),
    )


def advance(results, index, k):
    def count(rate, same_stages):
        if potential(index, "Newton", k)[0] < 2:
            return False
        for h in LONG:
            case = "Switch", h, rate
            e = index[*case, "Newton", k, 0]
            if not (e.passed() and e.shift.changed and e.work.units() <= 24 * h):
                return False
            p, m, work, stages = rivals(results, case, k)
            if max(p, m, stages if same_stages else work) >= 0:
                return False
        return True

    def rates(same_stages):
        return ",".join(str(r) for r in RATES if count(r, same_stages)) or "-"

    return rates(False), rates(True)


def gates(results, old, new):
    yield (
        "updates",
        "method",
        "original_families",
        "original_distinct",
        "revised_families",
        "revised_distinct",
        "revised_gate",
        "work_inverse",
        "stage_inverse",
    )
    revised = {k: row[-1] for k, *row in first.gates(new)}
    for k in SHORT:
        for method in first.METHODS:
            gate, work, stages = ("-",) * 3
            if method == "Newton":
                gate = revised[k]
                work, stages = advance(results, new, k)
            yield (
                k,
                method,
                *potential(old, method, k),
                *potential(new, method, k),
                gate,
                work,
                stages,
            )


def levels(results):
    yield (
        "family",
        "horizon",
        "inverse",
        "k",
        "newton",
        "uncertain",
        "posterior",
        "midpoint",
        "jacobi_work",
        "jacobi_stages",
        "work_limit",
        "stage_limit",
        "value_bound",
        "probability_bound",
        "policy_gain",
        "policy_loss",
        "root_error",
    )
    for case in first.conditions():
        if case[1] not in LONG:
            continue
        for k in SHORT:
            item = results[*case, "Newton", k, 0]
            e = item.revised
            yield (
                *case,
                k,
                int(e.passed()),
                e.score.uncertain,
                *rivals(results, case, k),
                *deadlines(case[1], k),
                *(
                    f"{x:.5g}"
                    for x in (
                        e.score.value_bound,
                        e.score.probability_bound,
                        *item.returns[:3],
                    )
                ),
            )


def policies(results):
    yield (
        "method",
        "initial",
        "cases",
        "qualified",
        "new",
        "unproved_entries",
        "unproved_choices",
        "worst_loss",
        "worst_gain",
        "worst_qualified_error",
        "worst_qualified_case",
        "audit_steps",
    )
    for method, initial in [
        ("Serial", 0),
        *((m, 0) for m in first.METHODS),
        ("Newton", 1),
    ]:
        group = [
            x for key, x in results.items() if (key[3], key[5]) == (method, initial)
        ]
        good = [x for x in group if x.revised.passed()]
        worst = max(good, key=lambda x: x.returns.worst(), default=None)
        case = "-".join(str(worst.revised[i]) for i in (0, 1, 2, 4)) if worst else "-"
        yield (
            method,
            initial,
            len(group),
            len(good),
            sum(not x.original.passed() for x in good),
            sum(x.revised.score.uncertain > 0 for x in good),
            sum(x.revised.score.uncertain for x in good),
            f"{max(x.returns.loss for x in group):.5g}",
            f"{max(x.returns.gain for x in group):.5g}",
            f"{worst.returns.worst():.5g}" if worst else "-",
            case,
            sum(x.revised.horizon for x in group),
        )


def diagnostic(results):
    yield (
        "family",
        "horizon",
        "inverse",
        "method",
        "steps",
        "initial",
        "changed",
        "slope_change",
        "original_value",
        "original_probability",
        *first.Accuracy._fields,
        "gain",
        "loss",
        "root_error",
        "policy_bound",
        *first.Work._fields,
        "units",
        "original",
        "pass",
    )
    for item in results.values():
        x, y, payout = item
        yield (
            *y[:6],
            *y.shift,
            x.score.value_bound,
            x.score.probability_bound,
            *y.score,
            *payout,
            *y.work,
            y.work.units(),
            int(x.passed()),
            int(y.passed()),
        )


def report(out):
    results = collect()
    old, new = check_original(results)
    if out is not None:
        out.mkdir()
        (out / "all.tsv").write_text(first.format_table(diagnostic(results)))
    for filename, rows in (
        ("gates.tsv", gates(results, old, new)),
        ("summary.tsv", first.summary(new)),
        ("limits.tsv", levels(results)),
        ("returns.tsv", policies(results)),
    ):
        data = first.format_table(rows)
        if out is None:
            if (HERE / filename).read_text() != data:
                raise ValueError(f"changed results in {filename}")
        else:
            (out / filename).write_text(data)
    print(f"Checked {len(old)} original and {len(results) - len(old)} extra schedules.")
    print(first.format_table(gates(results, old, new)), end="")


def frozen():
    first.frozen()
    paths = [
        "protocol.md",
        "bounds.py",
        "tables.py",
        "test_bounds.py",
        "test_tables.py",
        "../temporal/source.sha256",
        "../temporal/summary.tsv",
        "../temporal/gates.tsv",
    ]
    expected = "".join(
        f"{hashlib.sha256((HERE / p).read_bytes()).hexdigest()}  {p}\n"
        for p in sorted(paths)
    )
    if (HERE / "source.sha256").read_text() != expected:
        raise ValueError("unregistered inputs")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frozen()
    report(args.out)
