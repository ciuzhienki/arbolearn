"""Replay the fixed-budget halving study. See docs/performance/budget/halving/."""

import argparse
import csv
import math
import sys
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

ARCHIVE = Path(__file__).resolve().parents[5] / "docs/performance/budget/halving"
TASKS = ("Lake", "Cliff", "Contracts")
BUDGETS = (64, 256)
ORIGINAL = 511000
FITS = range(21960000, 21960128)
DEPTHS = (1, 2, 4, 8, 16, 32, 64, 128)
FLOORS = (1, 2, 8)
PANELS = (21950000, 21951000)
STARTS = ("Phase", "Indexed")
RAW = [
    "task",
    "fit",
    "episodes",
    "finalists",
    "depth",
    "visits",
    "solo",
    "calls",
    "test_calls",
    "prefix",
    "estimate",
    "held_verifier",
    "truth",
]
FIELDS = ("depth", "calls", "test_calls", "estimate", "held_verifier", "truth")
WORK = ["depth1", "calls1", "early", "gap_depth", "gap_calls", "gap_early"]
DEPTH = [
    "task",
    "fit",
    *WORK,
    "prefix",
    *[f"{k}{a}" for a in FLOORS for k in FIELDS if f"{k}{a}" not in WORK],
]
POLICY = ["fit", *[f"{s}{a}" for s in STARTS for a in (6, 12, 48)]]


def check(ok, context):
    if not ok:
        raise ValueError(context)


def rows(path, header):
    with path.open() as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == header, path)
        for row in reader:
            check(None not in row and None not in row.values(), (path, reader.line_num))
            yield row


def records(path, name, scheme=None):
    lines = path.read_text().splitlines()
    check(sum("test result: ok." in line for line in lines) == 1, path)
    if scheme:
        stream = [
            line.partition("halving_starts=")[2]
            for line in lines
            if "halving_starts=" in line
        ]
        check(stream == [scheme], (path, stream))
    for line in lines:
        _, prefix, data = line.partition(name + ",")
        if prefix:
            yield data.split(",")


def save(path, header, data):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, header, lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def collect(source, dest):
    # The two Rust drivers rerun the full one-survivor decision independently.
    cases = {
        (task, fit, n): {"task": task, "fit": fit}
        for task, fit, n in product(TASKS, [ORIGINAL, *FITS], BUDGETS)
    }
    coverage = {
        (64, 1): (30, 16),
        (64, 2): (21, 0),
        (64, 8): (8, 0),
        (256, 1): (120, 64),
        (256, 2): (77, 0),
        (256, 8): (32, 0),
    }
    for r in rows(source / "depth.csv", RAW):
        fit, n, a = map(int, (r["fit"], r["episodes"], r["finalists"]))
        row = cases[r["task"], fit, n]
        check(fit in FITS and f"depth{a}" not in row, r)
        check((int(r["visits"]), int(r["solo"])) == coverage[n, a], r)
        if a == 1:
            row["prefix"] = r["prefix"]
        else:
            check(r["prefix"] == r["estimate"], r)
        row.update({f"{key}{a}": r[key] for key in FIELDS})
    for task, seed, budget, rule, limit, work, short, full in records(
        source / "tail.log", "tail"
    ):
        fit, n = int(seed), int(budget)
        row = cases[task, fit, n]
        check(int(work) == 3 * n // 4, row)
        if rule == "action":
            check("early" not in row, row)
            if fit != ORIGINAL:
                check((limit, full) == (row["depth1"], row["calls1"]), ("replay", row))
            row.update(depth1=limit, calls1=full, early=short)
        else:
            check(rule == "gap" and "gap_early" not in row, row)
            row.update(gap_depth=limit, gap_calls=full, gap_early=short)
    dest.mkdir(parents=True, exist_ok=True)
    for n in BUDGETS:
        save(
            dest / f"depth-{n}.csv",
            DEPTH,
            (cases[t, s, n] for t, s in product(TASKS, [ORIGINAL, *FITS])),
        )
    for panel in PANELS:
        scores = {s: {"fit": s} for s in range(panel, panel + 256)}
        for scheme in STARTS:
            path = source / f"{panel}-{scheme.lower()}.log"
            for seed, budget, floor, reward in records(path, "pendulum", scheme):
                row = scores[int(seed)]
                key = scheme + floor
                check(
                    budget == "192" and key in POLICY and key not in row,
                    (path, seed, key),
                )
                row[key] = reward
        save(dest / f"pendulum-{panel}.csv", POLICY, scores.values())


def load(root):
    depth, policies, held = {}, {}, {}
    for n in BUDGETS:
        for r in rows(root / f"depth-{n}.csv", DEPTH):
            task, fit = r.pop("task"), int(r.pop("fit"))
            key = (task, fit, n)
            check(key not in depth, key)
            if fit == ORIGINAL:
                check(all(not x for k, x in r.items() if k not in WORK), key)
                r = {k: r[k] for k in WORK}
            d = {
                k: int(v)
                if k in WORK or k.startswith(("depth", "calls", "test_calls"))
                else float(v)
                for k, v in r.items()
            }
            check(all(map(math.isfinite, d.values())), key)
            for limit, full, early in [
                ("depth1", "calls1", "early"),
                ("gap_depth", "gap_calls", "gap_early"),
            ]:
                check(
                    d[limit] in DEPTHS
                    and d[early] >= 3 * n // 4
                    and d[full] - d[early] >= n // 4,
                    key,
                )
            if fit != ORIGINAL:
                for a in FLOORS:
                    limit = d[f"depth{a}"]
                    check(
                        limit in DEPTHS
                        and d[f"calls{a}"] >= n
                        and d[f"test_calls{a}"] >= 64,
                        key,
                    )
                    test = tuple(
                        d[f"{k}{a}"] for k in ("held_verifier", "truth", "test_calls")
                    )
                    check(held.setdefault((task, fit, limit), test) == test, key)
            depth[key] = d
    check(
        depth.keys() == set(product(TASKS, [ORIGINAL, *FITS], BUDGETS)),
        "wrong depth panel",
    )
    for panel in PANELS:
        for r in rows(root / f"pendulum-{panel}.csv", POLICY):
            fit = int(r.pop("fit"))
            check(fit in range(panel, panel + 256) and fit not in policies, fit)
            policies[fit] = {k: float(v) for k, v in r.items()}
            check(all(map(math.isfinite, policies[fit].values())), fit)
    check(len(policies) == 512, "wrong Pendulum panel")
    return depth, policies


def mean_se(xs):
    return f"{fmean(xs):+.6g} ± {stdev(xs) / math.sqrt(len(xs)):.4g}"


def effect(seeds, ds):
    worst = min(ds)
    return (
        f"{mean_se(ds)}  wins={sum(x > 0 for x in ds)} losses={sum(x < 0 for x in ds)}"
        f"  worst={worst:+.6g} at {seeds[ds.index(worst)]}"
    )


def summarize(depth, policies):
    print("Mean change ± paired sample standard error across fits")
    for task, n in product(TASKS, BUDGETS):
        group = [depth[task, s, n] for s in FITS]
        print(f"\n{task} budget={n}")
        for a in (1, 8):
            ds = [r["truth2"] - r[f"truth{a}"] for r in group]
            changed = sum(r["depth2"] != r[f"depth{a}"] for r in group)
            print(f"  2 vs {a}  changed={changed}  {effect(FITS, ds)}")
            for cols in (["calls"], ["test_calls"], ["calls", "test_calls"]):
                x, y = (sum(r[f"{k}{b}"] for r in group for k in cols) for b in (2, a))
                print(f"    {'+'.join(cols)} {100 * (x - y) / y:+.2f}%")
        err = [
            [(r[k] - r[f"held_verifier{a}"]) ** 2 for r in group]
            for k, a in [
                ("prefix", 1),
                ("estimate1", 1),
                ("estimate2", 2),
                ("estimate8", 8),
            ]
        ]
        print("  MSE before, 1, 2, 8", *(f"{fmean(v):.7g}" for v in err))
        delta = [x - y for x, y in zip(err[1], err[0], strict=True)]
        print(
            f"  suffix MSE change {mean_se(delta)} ({100 * fmean(delta) / fmean(err[0]):+.2f}%)"
        )
        original = depth[task, ORIGINAL, n]
        for label, full, early in (
            ("action", "calls1", "early"),
            ("gap", "gap_calls", "gap_early"),
        ):
            saves = [r[full] - r[early] for r in group]
            pct = 100 * sum(saves) / sum(r[full] for r in group)
            print(
                f"  {label} saved rows {mean_se(saves)} ({pct:.2f}%), seed {ORIGINAL} rows {original[full]} -> {original[early]}"
            )
    for name, panel in [
        ("128 fits per task", [r for (_, s, _), r in depth.items() if s != ORIGINAL]),
        ("Original 256-trial study", [depth[t, ORIGINAL, 256] for t in TASKS]),
    ]:
        full = sum(r["calls1"] + r["gap_calls"] for r in panel)
        early = sum(r["early"] + r["gap_early"] for r in panel)
        print(
            f"{name}  {full:,} -> {early:,} rows ({100 * (full - early) / full:.2f}% saved)"
        )
    for a in (6, 48):
        for panel in (*PANELS, None):
            seeds = sorted(policies) if panel is None else range(panel, panel + 256)
            print(f"\nPendulum 12 vs {a}  first={seeds[0]}  fits={len(seeds)}")
            x, y = (
                [policies[s][f"{k}12"] - policies[s][f"{k}{a}"] for s in seeds]
                for k in STARTS
            )
            paired = list(zip(x, y, strict=True))
            for scheme, ds in zip(
                (*STARTS, "Within fit"),
                (x, y, [(i + j) / 2 for i, j in paired]),
                strict=True,
            ):
                print(f"  {scheme} {effect(seeds, ds)}")
            print("  losses on both", sum(i < 0 and j < 0 for i, j in paired))


def losses(depth, policies):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "task",
            "fit",
            "budget",
            "starts",
            "candidate",
            "control",
            "candidate_depth",
            "control_depth",
            "candidate_score",
            "control_score",
            "difference",
        ]
    )
    for (task, s, n), r in depth.items():
        if s != ORIGINAL:
            for a in (1, 8):
                x, y = r["truth2"], r[f"truth{a}"]
                if x < y:
                    out.writerow(
                        [
                            task,
                            s,
                            n,
                            "by_trial",
                            2,
                            a,
                            r["depth2"],
                            r[f"depth{a}"],
                            x,
                            y,
                            x - y,
                        ]
                    )
    for s, r in policies.items():
        for scheme, a in product(STARTS, (6, 48)):
            x, y = r[f"{scheme}12"], r[f"{scheme}{a}"]
            if x < y:
                out.writerow(["Pendulum", s, 192, scheme, 12, a, "", "", x, y, x - y])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=2, type=Path, metavar=("RAW", "OUTPUT"))
    parser.add_argument(
        "--losses",
        action="store_true",
        help="emit individual adverse comparisons as CSV",
    )
    args = parser.parse_args()
    if args.collect:
        collect(*args.collect)
    (losses if args.losses else summarize)(
        *load(args.collect[1] if args.collect else ARCHIVE)
    )
