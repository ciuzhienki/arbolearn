"""Check the frozen design and reconstruct all paired measurements."""

import argparse
import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from statistics import NormalDist, fmean, variance

from build import ROOT
from register import HISTORY
from replay import (
    BUDGETS,
    FIXED,
    GAMES,
    HERE,
    SIZES,
    UNIT,
    check_seeds,
    emit,
    read,
    require,
    select,
    sha,
    text_json,
)

ALPHA = 0.05 / 62
Z = NormalDist().inv_cdf(1 - ALPHA)
Z_BOTH = NormalDist().inv_cdf(1 - ALPHA / 2)
META = (
    "registration.json",
    "source.sha256",
    "seeds.json",
    "selected.tsv",
    "frozen.json",
)
RAW = tuple(f"{p}.{suffix}.gz" for p in SIZES for suffix in ("oracle", "tsv"))
ALL = (*META, *RAW, "clocks.tsv")


def table(heading, rows):
    def value(x):
        return f"{x:.9f}" if isinstance(x, float) else str(x)

    return (
        heading.replace(" ", "\t")
        + "\n"
        + "".join("\t".join(map(value, row)) + "\n" for row in rows)
    )


def hashes(path, files):
    return "".join(f"{sha((path / n).read_bytes())}  {n}\n" for n in sorted(files))


def check_files(path):
    require({p.name for p in path.iterdir()} == set(ALL), "inventory")
    require(
        all(not p.is_symlink() and p.is_file() for p in path.iterdir()), "file type"
    )
    data = json.loads((path / "registration.json").read_text())
    seeds = json.loads((path / "seeds.json").read_text())
    check_seeds(seeds)
    require(sha(text_json(seeds).encode()) == data["seeds"], "seed commitment")
    require(data["history"] == HISTORY, "opening history")
    require(
        data["runner"]
        == {
            n: sha((HERE / n).read_bytes()) for n in ("run.py", "replay.py", "means.py")
        },
        "runner commitment",
    )
    inputs = path / "source.sha256"
    require(sha(inputs.read_bytes()) == data["source"], "source inventory")
    names = [line.split("  ", 1)[1] for line in inputs.read_text().splitlines()]
    require(all((ROOT / n).resolve().is_relative_to(ROOT) for n in names), "input path")
    emit(inputs, hashes(ROOT, names), False)
    clocks = (path / "clocks.tsv").read_text().splitlines()
    require(
        clocks[0].split() == ["phase", "wall_ns", "user_ns", "system_ns", "workers"],
        "clock labels",
    )
    for phase, line in zip(
        ("openings", "dev", "lock", "a", "b", "audit"), clocks[1:], strict=True
    ):
        stage, wall, user, system, workers = line.split()
        require(
            stage == phase and int(wall) > 0 and min(int(user), int(system)) >= 0,
            "clock",
        )
        require(workers in ("1", "2"), "worker count")
    return seeds, data["openings"]


def panel_check(path, panel, roots):
    with gzip.open(path / f"{panel}.oracle.gz", "rt") as check:
        for root in roots:
            require(root.oracle()[1] == next(check), "independent scores")
        require(next(check, None) is None, "extra oracle output")


def load_panel(job):
    path, salts, panel, methods = job
    roots = list(read(path, salts, panel, methods))
    panel_check(path, panel, roots)
    return roots


def all_roots(path, workers):
    salts, expected = check_files(path)
    dev, methods = select(path, salts, False)
    panel_check(path, "dev", dev)
    jobs = [(path, salts, panel, methods) for panel in ("a", "b")]
    if workers == 1:
        first, second = map(load_panel, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            first, second = pool.map(load_panel, jobs)
    masks = [f"{r.task} {r.masks[0]:x} {r.masks[1]:x}\n" for r in dev + first + second]
    require(len(set(masks)) == len(masks), "duplicate root")
    require(sha("".join(masks).encode()) == expected, "opening hash")
    return dev, first + second, methods


@cache
def upper(count, size):
    """Invert a binomial CDF in log space."""
    require(0 <= count <= size and size > 0, "risk count")
    if count == size:
        return 1.0
    if count == 0:
        return -math.expm1(math.log(ALPHA) / size)
    coeff = [
        math.lgamma(size + 1) - math.lgamma(j + 1) - math.lgamma(size - j + 1)
        for j in range(count + 1)
    ]
    left, right = 0.0, 1.0
    for _ in range(56):
        x = (left + right) / 2
        base = size * math.log1p(-x)
        rate = math.log(x) - math.log1p(-x)
        mass = math.fsum(math.exp(base + c + j * rate) for j, c in enumerate(coeff))
        if mass < ALPHA:
            right = x
        else:
            left = x
    return right


def estimate(strata):
    n = len(strata)
    gain = fmean(fmean(group) for group in strata)
    se = math.sqrt(math.fsum(variance(group) / len(group) for group in strata)) / n
    return gain, se


def matrix(stage, roots, arms):
    for task in GAMES:
        sample = [r for r in roots if r.task == task]
        values = [max(r.v.values()) for r in sample]
        best = [max(r.mu.values()) for r in sample]
        oracle = [r.v[max(r.mu, key=r.mu.get)] for r in sample]
        mixed = sum(len(set(r.v.values())) > 1 for r in sample)
        n = len(sample)
        for budget in BUDGETS:
            for name in arms:
                choices = [r.choices[name, budget] for r in sample]
                pairs = list(zip(sample, choices, strict=True))
                v = [r.v[c.choice] for r, c in pairs]
                mu = [r.mu[c.choice] for r, c in pairs]
                counts = [
                    sum(getattr(c, key) for c in choices)
                    for key in ("visits", "rows", "plies", "solved", "ns")
                ]
                leader = sum(c.leaders for c in choices)
                adaptive = (
                    sum(budget - len(r.v) for r in sample)
                    if name.startswith("E")
                    else 0
                )
                yield [
                    stage,
                    task,
                    budget,
                    name,
                    n,
                    mixed,
                    sum(a == b for a, b in zip(values, v, strict=True)),
                    fmean(v),
                    fmean(mu) / UNIT,
                    (sum(best) - sum(mu)) / (n * UNIT),
                    (sum(values) - sum(v)) / n,
                    (sum(values) - sum(oracle)) / n,
                    (sum(oracle) - sum(v)) / n,
                    leader,
                    adaptive,
                    *counts,
                ]


def effect(root, eb, control, budget, metric):
    payoff = getattr(root, metric)
    diff = (
        payoff[root.choices[eb, budget].choice]
        - payoff[root.choices[control, budget].choice]
    )
    return diff if metric == "v" else diff / UNIT


def bounds(roots, eb, control, metric):
    margin, floor = (0.005, -0.01) if metric == "mu" else (0.01, -0.02)
    both, cells = [], True
    for task in GAMES:
        samples = [
            [r for r in roots if r.task == task and r.panel == panel]
            for panel in ("a", "b")
        ]
        for budget in BUDGETS:
            groups = [
                [effect(r, eb, control, budget, metric) for r in s] for s in samples
            ]
            center, se = estimate(groups)
            lo = center - Z * se
            keep = se > 0 and lo > floor
            cells &= keep
            yield [
                control,
                metric,
                task,
                budget,
                *map(fmean, groups),
                center,
                se,
                lo,
                "-",
                floor,
                int(keep),
            ]
        both.extend(
            [
                [fmean(effect(r, eb, control, b, metric) for b in BUDGETS) for r in s]
                for s in samples
            ]
        )
    center, se = estimate(both)
    lo, hi = center - Z_BOTH * se, center + Z_BOTH * se
    panels = [fmean(map(fmean, both[i::2])) for i in range(2)]
    keep = cells and se > 0 and lo > margin and min(panels) > 0
    yield [
        control,
        metric,
        "both",
        "both",
        *panels,
        center,
        se,
        lo,
        hi,
        margin,
        int(keep),
    ]


def risks(roots, eb, controls):
    for task in GAMES:
        sample = [r for r in roots if r.task == task]
        mixed = sum(len(set(r.v.values())) > 1 for r in sample)
        n = len(sample)
        for budget in BUDGETS:
            for control in controls:
                move = [r.choices[eb, budget] for r in sample]
                base = [r.choices[control, budget] for r in sample]
                changes = [
                    (r.v[c.choice], r.v[m.choice])
                    for r, c, m in zip(sample, base, move, strict=True)
                ]
                severe = changes.count((1, -1))
                lost = sum(a > b for a, b in changes)
                damage = upper(severe, n)
                harm = upper(lost, n)
                steps = sum(d.plies for d in move)
                reference = sum(d.plies for d in base)
                comparable = control not in ("T16", "Zero")
                charged = 100 * steps <= 102 * reference if comparable else None
                yield [
                    control,
                    task,
                    budget,
                    n,
                    mixed,
                    severe,
                    changes.count((-1, 1)),
                    changes.count((1, 0)),
                    changes.count((0, -1)),
                    lost,
                    sum(a < b for a, b in changes),
                    severe / mixed if mixed else "-",
                    lost / mixed if mixed else "-",
                    damage,
                    harm,
                    int(damage < 0.05 and harm < 0.1),
                    steps,
                    reference,
                    int(charged) if comparable else "-",
                ]
                worst = min(range(n), key=lambda i: changes[i][1] - changes[i][0])
                a, b = changes[worst]
                case = sample[worst]
                if b < a:
                    yield [
                        control,
                        task,
                        budget,
                        case.panel,
                        case.index,
                        base[worst].choice,
                        move[worst].choice,
                        a,
                        b,
                    ]


def outputs(path, workers):
    dev, roots, methods = all_roots(path, workers)
    eb, ucb = methods[-2:]
    controls = (*FIXED, ucb)
    compares = []
    for c in controls:
        for metric in ("mu", "v") if c in ("SH", ucb) else ("v",):
            compares.extend(bounds(roots, eb, c, metric))
    mixed = list(risks(roots, eb, controls))
    dev_methods = tuple(dict.fromkeys(m for m, _ in dev[0].choices))
    cells = list(matrix("dev", dev, dev_methods)) + list(
        matrix("validation", roots, methods)
    )
    return {
        "matrix.tsv": table(
            "stage game budget method n mixed optimal v mu sampling_regret perfect_regret mismatch signed leader adaptive visits rows plies solved ns",
            cells,
        ),
        "paired.tsv": table(
            "control metric game budget a b mean se lower upper threshold passes",
            compares,
        ),
        "risks.tsv": table(
            "control game budget n mixed severe restored win_draw draw_loss worse better mixed_severe mixed_worse severe_upper worse_upper risk_ok eb_steps control_steps work_ok",
            (r for r in mixed if len(r) > 9),
        ),
        "cases.tsv": table(
            "control game budget panel index control_move eb_move control_v eb_v",
            (r for r in mixed if len(r) == 9),
        ),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    path = args.records
    dest = args.out or HERE
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        require(not any(args.out.iterdir()), "nonempty output")
    tables = outputs(path, args.workers)
    if args.out:
        for name in META:
            emit(dest / name, (path / name).read_text(), True)
    else:
        for name in META:
            emit(HERE / name, (path / name).read_text(), False)
    emit(dest / "records.sha256", hashes(path, ALL), bool(args.out))
    for file, payload in tables.items():
        emit(dest / file, payload, bool(args.out))
    print("Verified source, openings, every paid prefix, exact labels, and all tables.")


if __name__ == "__main__":
    main()
