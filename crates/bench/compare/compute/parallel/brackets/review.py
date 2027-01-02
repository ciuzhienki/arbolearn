"""Check three archived runs and rebuild the tables without solving models."""

import argparse
import struct
from collections import Counter
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "temporal"
LONG = (512, 2048)
RATES = (4, 64, 4096)
FAMILIES = ("Reset", "Stay", "Flip", "Wait", "Switch")
METHODS = ("Newton", "Jacobi", "Posterior", "Midpoint")
KS = (0, 1, 2, 4, 8, 16)
SCANS = ("Posterior", "Midpoint")
PREFIX = "family horizon inverse method"
META = "initial changed slope_change"
SCORE = (
    "value_error probability_error gap_error value_bound probability_bound gap_bound "
    "disagreements uncertain structural_ties tie_changes worst_regret"
)
COST = "paired_solves gradients compositions applications sums joins stages units"
INITIAL = f"{PREFIX} k {META} {SCORE} {COST} pass"
EXTRA = (
    f"{PREFIX} steps {META} original_value original_probability {SCORE} "
    f"gain loss root_error policy_bound {COST} original pass"
)
REMAP = {
    "k": "steps",
    "value_bound": "original_value",
    "probability_bound": "original_probability",
    "pass": "original",
}


def cases():
    for f in FAMILIES:
        for h in (32, 128, *LONG):
            for rate in (*RATES, 4 * h) if f == "Wait" else RATES:
                yield f, h, rate


def schedules(extended):
    for case in cases():
        f, h, _ = case
        yield *case, "Serial", 0, 0
        yield *case, "Jacobi", h - 1, 0
        for m in METHODS:
            steps = set(KS)
            if m == "Jacobi" or (extended and h in LONG):
                steps.update(range(9))
            if extended and h in LONG and m == "Jacobi":
                steps.update(range(16 * (h.bit_length() - 1) + 1))
            for k in sorted(steps):
                yield *case, m, k, 0
        if f == "Wait":
            for k in KS:
                yield *case, "Newton", k, 1


def load(path, extended):
    columns = (EXTRA if extended else INITIAL).split()
    header, *lines = path.read_text().splitlines()
    assert header.split("\t") == columns, path
    index = {}
    for key, line in zip(schedules(extended), lines, strict=True):
        values = line.split("\t")
        assert values[:6] == list(map(str, key)) and key not in index, (path, key)
        index[key] = dict(zip(columns, values, strict=True))
    assert len(index) == (7232 if extended else 2016)
    return index


def work(h, m, k):
    if m == "Serial":
        return h, 0, 0, 0, 0, 0, h, h
    depth = h.bit_length() - 1
    scans = 1 + (0 if m == "Jacobi" else k)
    stages = 3 * depth + k * (1 if m == "Jacobi" else 2 * depth)
    cost = 6 * h - 7 + k * (h if m == "Jacobi" else 3 * h - 3)
    return (
        (k + 1) * h,
        2 * h * k * (m == "Newton"),
        (h - 2) * scans,
        (h - 1) * scans,
        2 * h - 3,
        h - 1,
        stages,
        cost,
    )


def caps(h, k):
    *_, stages, units = work(h, "Newton", k)
    *_, base, readout = work(h, "Jacobi", 0)
    return (units - readout) // h, stages - base


def outcomes(data, initial):
    original = set()
    revised = set()
    same = {}
    tol = Decimal("1e-9")
    for key, r in data.items():
        f, h, rate, m, k, _ = key
        if key in initial:
            assert all(r[REMAP.get(n, n)] == v for n, v in initial[key].items()), key
        v = {n: Decimal(x) for n, x in r.items() if n not in ("family", "method")}
        assert all(x.is_finite() and x >= 0 for x in v.values()), key
        assert tuple(int(r[n]) for n in COST.split()) == work(h, m, k), key
        assert int(r["structural_ties"]) == h * (f == "Wait"), key
        features = (int(r["changed"]), r["slope_change"], int(r["structural_ties"]))
        assert same.setdefault((f, h, rate), features) == features, key
        for name in ("value", "probability", "gap"):
            assert v[name + "_error"] <= v[name + "_bound"] + tol, key
        assert v["value_bound"] <= v["original_value"] + tol, key
        assert v["probability_bound"] <= v["original_probability"] + tol, key
        assert max(v["probability_bound"], v["original_probability"]) <= 1, key
        assert (
            v["root_error"] <= max(v["gain"], v["loss"]) <= v["policy_bound"] + tol
        ), key
        for target, col, value, prob in (
            (original, "original", "original_value", "original_probability"),
            (revised, "pass", "value_bound", "probability_bound"),
        ):
            if (
                not v["disagreements"]
                and v[value] <= Decimal("1e-4")
                and v[prob] <= Decimal("1e-5")
            ):
                target.add(key)
            assert r[col] == str(int(key in target)), key
        if m == "Serial" or k == h - 1:
            assert key in original, key
    assert original <= revised
    return original, revised


def compare_architectures(arm, x86):
    def bits(x):
        return int.from_bytes(struct.pack(">d", x), "big")

    differences = Counter()
    maximum = 0
    for key, r in arm.items():
        other = x86[key]
        if r == other:
            continue
        assert {n for n in r if r[n] != other[n]} == {"probability_bound"}, key
        assert key[0] in ("Reset", "Stay", "Flip"), key
        a, b = map(float, (r["probability_bound"], other["probability_bound"]))
        differences[bits(a) - bits(b)] += 1
        maximum = max(maximum, abs(a - b))
    assert differences == {-4: 25, -3: 28, -2: 11, 2: 359, 3: 445, 4: 156}, differences
    assert maximum == 2**-51
    print(
        f"{differences.total()} probability bounds differ. Maximum {maximum:.6g}, 4 binary64 steps."
    )


def table(path, header, rows):
    lines = [header.replace(" ", "\t"), *("\t".join(map(str, row)) for row in rows)]
    assert path.read_bytes() == ("\n".join(lines) + "\n").encode(), path


def summary(data, passed):
    def marks(case, method, start=0):
        return "".join("+" if (*case, method, k, start) in passed else "." for k in KS)

    for c in cases():
        row = data[*c, "Newton", 0, 0]
        yield (
            *c,
            row["changed"],
            row["structural_ties"],
            *(marks(c, m) for m in METHODS),
            marks(c, "Newton", 1) if c[0] == "Wait" else "-",
        )


def earliest(passed, c, m, cap, registered=False):
    counts = KS if registered else range(cap + 1)
    return next((k for k in counts if k <= cap and (*c, m, k, 0) in passed), -1)


def potential(passed, m, k):
    names = set()
    for f in FAMILIES[:4]:
        qualifying = sum(
            all(
                (f, h, l, m, k, 0) in passed
                and 2 * work(h, m, k)[-2] <= h
                and work(h, m, k)[0] <= 9 * h
                for h in LONG
            )
            for l in RATES
        )
        if qualifying >= 2:
            names.add(f)
    return len(names), len({"Stay" if f == "Flip" else f for f in names})


def penalties(data, passed, k, mode):
    def wins(h, rate):
        c = "Switch", h, rate
        key = (*c, "Newton", k, 0)
        if (
            key not in passed
            or not int(data[key]["changed"])
            or work(h, "Newton", k)[-1] > 24 * h
        ):
            return False
        if any(earliest(passed, c, m, k, mode == "registered") >= 0 for m in SCANS):
            return False
        units, stages = caps(h, k)
        cap = {"registered": k, "work": units, "stage": stages}[mode]
        return earliest(passed, c, "Jacobi", cap) < 0

    return [l for l in RATES if all(wins(h, l) for h in LONG)]


def old_gates(data, passed):
    for k in KS[:-1]:
        mechanism = sum(
            all(
                (f, h, l, "Newton", k, 0) in passed
                and earliest(passed, (f, h, l), "Jacobi", k) < 0
                for h in LONG
            )
            for f in ("Stay", "Flip")
            for l in RATES
        )
        n, d = potential(passed, "Newton", k)
        ok = k in (4, 8) and n >= 2
        count = len(penalties(data, passed, k, "registered"))
        yield k, mechanism, n, d, int(ok), count, int(ok and count > 0)


def gates(data, original, revised):
    for k in (4, 8):
        for m in METHODS:
            new = potential(revised, m, k)
            tail = ("-", "-", "-")
            if m == "Newton":
                modes = ("registered", "work", "stage")
                rates = {
                    mode: penalties(data, revised, k, mode) if new[0] >= 2 else []
                    for mode in modes
                }
                tail = (
                    int(bool(rates["registered"])),
                    *(",".join(map(str, rates[mode])) or "-" for mode in modes[1:]),
                )
            yield k, m, *potential(original, m, k), *new, *tail


def limits(data, passed):
    for c in cases():
        if c[1] not in LONG:
            continue
        for k in (4, 8):
            key = (*c, "Newton", k, 0)
            row = data[key]
            j, s = caps(c[1], k)
            fields = ("value_bound", "probability_bound", "gain", "loss", "root_error")
            yield (
                *c,
                k,
                int(key in passed),
                row["uncertain"],
                *(earliest(passed, c, m, k) for m in SCANS),
                earliest(passed, c, "Jacobi", j),
                earliest(passed, c, "Jacobi", s),
                j,
                s,
                *(format(float(row[n]), ".5g") for n in fields),
            )


def returns(data, original, revised):
    def peak(key):
        return max(Decimal(data[key][n]) for n in ("loss", "gain"))

    for m, start in [*((m, 0) for m in ("Serial", *METHODS)), ("Newton", 1)]:
        group = [key for key in data if (key[3], key[5]) == (m, start)]
        good = [key for key in group if key in revised]
        worst = max(good, key=peak)
        name = "-".join(str(worst[i]) for i in (0, 1, 2, 4))
        unsure = [int(data[key]["uncertain"]) for key in good]
        yield (
            m,
            start,
            len(group),
            len(good),
            len(set(good) - original),
            sum(x > 0 for x in unsure),
            sum(unsure),
            *(
                format(max(float(data[key][n]) for key in group), ".5g")
                for n in ("loss", "gain")
            ),
            format(float(peak(worst)), ".5g"),
            name,
            sum(key[1] for key in group),
        )


def review(records):
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    initial = load(records / "initial.tsv", False)
    arm, x86 = (load(records / (name + ".tsv"), True) for name in ("aarch64", "x86_64"))
    compare_architectures(arm, x86)
    for data in (arm, x86):
        old, new = outcomes(data, initial)
        for folder, passed in (
            (FIRST, old & initial.keys()),
            (HERE, new & initial.keys()),
        ):
            table(
                folder / "summary.tsv",
                "family horizon inverse changed structural_ties Newton Jacobi Posterior Midpoint Newton_one",
                summary(data, passed),
            )
        table(
            FIRST / "gates.tsv",
            "updates mechanism_pairs families distinct potential switch_penalties engineering",
            old_gates(data, old & initial.keys()),
        )
        table(
            HERE / "gates.tsv",
            "updates method original_families original_distinct revised_families revised_distinct revised_gate work_inverse stage_inverse",
            gates(data, old, new),
        )
        table(
            HERE / "limits.tsv",
            "family horizon inverse k newton uncertain posterior midpoint jacobi_work jacobi_stages work_limit stage_limit value_bound probability_bound policy_gain policy_loss root_error",
            limits(data, new),
        )
        table(
            HERE / "returns.tsv",
            "method initial cases qualified new unproved_entries unproved_choices worst_loss worst_gain worst_qualified_error worst_qualified_case audit_steps",
            returns(data, old, new),
        )
    print(
        f"Checked {len(initial)} initial and {len(arm)} schedules per architecture. All tables agree."
    )
    print(
        f"New qualifications on initial schedules {len((new - old) & initial.keys())}, on additional schedules {len(new - old - initial.keys())}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    review(parser.parse_args().records)
