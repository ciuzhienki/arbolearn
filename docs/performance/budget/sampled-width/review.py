"""Replay the loss tables and the adverse comparisons from the three width runs."""

import argparse
import csv
import hashlib
import io
import lzma
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent
HASHES = {
    "width": "a0eb5c2846ad5ddba2f01e7869522893a70526adbfcc5831b3c847b0d05fae9e",
    "iid": "4bb2e047b442a301b85a14c6712a4166a5ed275495adfe334e19b34906552e82",
    "stratified": "6f87f901f107e9394f025b2c421bf3b50cf7beb99a1ec312435ec16683919f38",
}
TASKS = {
    "deterministic": ("Deterministic control", 4),
    "stochastic": ("Noisy control", 4),
    "contracts": ("Contracts", 3),
    "pendulum": ("Pendulum", 1),
}
MODES = ("Uct", "Auto", "Fixed8")
SIZES = (16, 64, 256)


def load(name, raw):
    path = f"{name}.csv"
    data = lzma.decompress((HERE / f"{path}.xz").read_bytes())
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"unexpected {path}")
    if raw is not None and (raw / path).read_bytes() != data:
        raise ValueError(f"new {path} differs from the archived run")
    loss = defaultdict(dict)
    offers = defaultdict(set)
    visits = 0
    for row in csv.DictReader(io.StringIO(data.decode())):
        key = row["task"], int(row["budget"]), row["mode"]
        seed = int(row["seed"])
        if seed in loss[key]:
            raise ValueError(f"repeated observation {key} {seed}")
        loss[key][seed] = float(row["loss"])
        if row["oracle"] and float(row["oracle"]) == 0:
            offers[key].add(seed)
        visits += int(row["samples"])
    expected = (7200, 7225344) if name == "width" else (14400, 14343168)
    if (sum(map(len, loss.values())), visits) != expected:
        raise ValueError(f"unexpected row or visit count in {path}")
    return loss, offers


def differences(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("unpaired runs")
    return {s: x - b[s] for s, x in a.items()}


def estimate(values, digits):
    values = list(values)
    if not any(values):
        return "0"
    mean = fmean(values)
    error = stdev(values) / sqrt(len(values))
    return f"{mean:+,.{digits}f} ± {error:,.{digits}f}".replace("-", "−")


def line(*cells):
    return ("| " + " | ".join(map(str, cells)) + " |").replace("|  |", "| |")


def tables(base, iid, stratified):
    for task, (title, digits) in TASKS.items():
        for size in SIZES:
            uct, auto, fixed = (base[task, size, mode] for mode in MODES)
            means = [f"{fmean(x.values()):,.{digits}f}" for x in (uct, auto, fixed)]
            yield line(
                title if size == 16 else "",
                size,
                *means,
                estimate(differences(auto, uct).values(), digits),
                estimate(differences(auto, fixed).values(), digits),
            )

    # The same seed runs at all three widths. Aggregate before estimating the standard error.
    for task, (title, digits) in TASKS.items():
        cells = []
        starts = 64 if task == "pendulum" else 512
        for mode in MODES:
            rows = defaultdict(list)
            for size in (*SIZES, 25, 81, 225):
                key = task, size, mode
                for seed, d in differences(stratified[key], iid[key]).items():
                    rows[seed].append(d)
            if len(rows) != starts or any(len(row) != 3 for row in rows.values()):
                raise ValueError(f"wrong number of starts for {task}")
            cells.append(estimate(map(fmean, rows.values()), digits))
        yield line(title, starts, *cells)


def check_losses(base, iid, stratified):
    small, mid, wide = (base["contracts", b, "Auto"] for b in SIZES)
    for a, b, count in [(mid, small, 16), (wide, mid, 17)]:
        if sum(d > 0 for d in differences(a, b).values()) != count:
            raise ValueError("different budget losses")
    key = ("contracts", 64, "Auto")
    a, b = stratified[key], iid[key]
    losses = {s for s, d in differences(a, b).items() if d > 0}
    if len(losses) != 52 or sum(b[s] == 0 for s in losses) != 39:
        raise ValueError("different coverage losses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="compare all three new CSV files")
    parser.add_argument("--readme", action="store_true", help="check the article")
    args = parser.parse_args()
    (base, _), (iid, old), (stratified, new) = (load(n, args.raw) for n in HASHES)
    key = ("contracts", 64, "Auto")
    if (len(old[key]), len(new[key])) != (169, 256):
        raise ValueError("unexpected offer counts")
    check_losses(base, iid, stratified)
    rows = list(tables(base, iid, stratified))
    if args.readme:
        text = HERE.with_suffix(".md").read_text()
        for group in (rows[:12], rows[12:]):
            if "\n".join(group) not in text:
                raise ValueError("article and recomputed losses differ")
    print(*rows, sep="\n")


if __name__ == "__main__":
    main()
