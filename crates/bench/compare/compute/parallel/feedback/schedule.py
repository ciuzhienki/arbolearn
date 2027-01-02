"""Collect one complete development, validation or held-out panel."""
# usage: python3 -BS schedule.py DIRECTORY PANEL --worker FILE --airfoil FILE --key FILE [--jobs N]

import argparse
import csv
import gzip
import hashlib
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from build import HERE, inventory, sha

CASES = ("flat", "choice", "small", "skew", "shift", "storage", "airfoil")
WIDTH = dict(zip(CASES, (256, 128, 16, 128, 128, 41, 32), strict=True))
PANELS = ("dev", "validation", "a", "b")
COUNTS = (8, 12, 48, 48)
RIDGE = ("logfit", "temperature", "quota-fit", "full-fit")
SIGNALS = (
    "winner",
    "budget",
    "fill",
    "feedback",
    "once",
    "impute",
    "inverse",
    "limited",
    "pairs",
    "pair",
    "static",
    "subset",
    "hajek",
    "inclusion",
)
METHODS = (*SIGNALS, "full", "quota", *RIDGE, "prior")
STEPS = (1, 4, 16, 64, 256, 512)
POWERS = (-1, 0, 0.5, 0.9, 1, 1.25)
AIRFOIL = "74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3"
HEADER = {
    "fit": "panel seed task method rate step paid unique updates projected clipped kl tv gap agree regret changed ns theta",
    "risk": "panel seed task method power paid kl error variance signal inner negative frequency p99 maximum",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read_key(panel, path):
    key = bytes.fromhex(path.read_text().strip())
    digest = hashlib.sha256(key).hexdigest()
    check(
        len(key) == 32
        and f"| {panel} | {COUNTS[PANELS.index(panel)]} | `{digest}`"
        in (HERE / "protocol.md").read_text(),
        "wrong key",
    )
    return key


def seed(key, kind, case, i):
    raw = hashlib.sha256(key + f"{kind}/{case}/{i}".encode("ascii")).digest()
    return int.from_bytes(raw[:8], "big")


def grid(method):
    if method == "prior":
        return (0.0,)
    if method in RIDGE:
        return (1e-8, 1e-5, 1e-3, 0.1, 1.0, 10.0)
    return (1 / 32, 1 / 8, 1 / 2, 1.0, 2.0, 4.0)


def rates(folder, panel):
    if panel == "dev":
        return {(case, m): grid(m) for case in CASES for m in METHODS}
    source = "dev" if panel == "validation" else "validation"
    result = {}
    with (folder / source / "selected.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["task"], row["method"]
            check(key not in result, "duplicate selection")
            result[key] = tuple(float(x) for x in row["rates"].split(","))
    check(
        set(result) == {(case, m) for case in CASES for m in METHODS},
        "incomplete selection",
    )
    for (_, m), choices in result.items():
        count = 2 if source == "dev" and m != "prior" else 1
        check(
            len(set(choices)) == len(choices) == count and set(choices) <= set(grid(m)),
            "wrong rate",
        )
    return result


def jobs(panel, key, kind, settings):
    j = PANELS.index(panel)
    for i in range(COUNTS[j]):
        for case in CASES:
            values = (
                [(m, r) for m in METHODS for r in settings[case, m]]
                if kind == "fit"
                else [(m, r) for m in SIGNALS if m != "limited" for r in POWERS]
            )
            world = seed(key, kind, case, i)
            values.sort(
                key=lambda x: hashlib.sha256(f"{world}/{x}".encode("ascii")).digest()
            )
            yield j, world, case, values


def command(kind, job):
    j, world, case, values = job
    opts = " ".join(f"{m}@{r}" for m, r in values)
    return f"{kind} {j} {world} {case} {opts}\n"


def verify(kind, job, rows):
    j, world, case, values = job
    stops = STEPS if kind == "fit" else (None,)
    keys = [(m, r, step) for m, r in values for step in stops]
    check(len(rows) == len(keys), "incomplete run")
    paid = {}
    for row, (m, r, step) in zip(rows, keys, strict=True):
        fields = row.split("\t")
        check(len(fields) == len(HEADER[kind].split()), "wrong field count")
        check(
            fields[:4] == [str(j), str(world), case, m] and float(fields[4]) == r,
            "row identity",
        )
        if kind == "fit":
            check(int(fields[5]) == step, "step")
            count, unique, updates = map(int, fields[6:9])
            check(
                0 <= unique <= count <= step * WIDTH[case] and 0 <= updates <= step,
                "cost",
            )
            check(case == "airfoil" or count == unique, "unexpected cache")
            check(
                0 <= float(fields[11]) and 0 <= float(fields[12]) <= 1.0000000001,
                "loss",
            )
            check(len(fields[-1].split(",")) == 8, "parameter count")
            numbers = fields[4:-1] + fields[-1].split(",")
        else:
            count = int(fields[5])
            check(128 <= count <= 128 * WIDTH[case], "charge")
            check(float(fields[6]) >= 0 and float(fields[7]) >= 0, "loss")
            check(
                m not in ("feedback", "once", "pairs", "pair", "inverse")
                or r != 1
                or float(fields[7]) < 1e-24,
                "noise at agreement",
            )
            numbers = fields[4:]
        check(all(math.isfinite(float(x)) for x in numbers), "invalid number")
        if m in (*SIGNALS, "temperature", "logfit"):
            check(paid.setdefault(step, count) == count, "unequal sparse charge")
    if kind == "fit":
        for row in rows:
            v = row.split("\t")
            step, count = int(v[5]), int(v[6])
            if v[3] in ("quota", "quota-fit"):
                check(count == paid[step] // WIDTH[case] * WIDTH[case], "quota")
            if v[3] in ("full", "full-fit"):
                check(count == step * WIDTH[case], "full charge")
            if v[3] == "prior":
                check(count == 0, "prior charge")


def select(directory, panel):
    scores = {}
    with gzip.open(directory / "fit.tsv.gz", "rt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["step"]) in (64, 512):
                k = row["task"], row["method"], float(row["rate"])
                scores.setdefault(k, []).append(math.log(float(row["kl"]) + 1e-12))
    with (directory / "selected.tsv").open("x") as out:
        print("task", "method", "rates", "best_score", "control", sep="\t", file=out)
        for case in CASES:
            rankings = {}
            for m in METHODS:
                rankings[m] = sorted(
                    (fmean(vals), r, m)
                    for (task, name, r), vals in scores.items()
                    if task == case and m == name
                )
            best = min(
                ranked[0]
                for m, ranked in rankings.items()
                if m not in ("pairs", "pair", "static", "full", "full-fit")
            )
            for m, ranked in rankings.items():
                retain = ranked[: 2 if panel == "dev" else 1]
                choices = ",".join(str(v[1]) for v in retain)
                print(
                    case,
                    m,
                    choices,
                    ranked[0][0],
                    int(ranked[0] == best),
                    sep="\t",
                    file=out,
                )


def run(args):
    key = read_key(args.panel, args.key)
    settings = rates(args.directory, args.panel)
    out = args.directory / args.panel
    check(sha(args.airfoil) == AIRFOIL, "airfoil data")
    manifest = args.worker.parent / "inputs.sha256"
    check(manifest.read_text() == inventory(), "changed worker inputs")
    out.mkdir(parents=True)
    (out / "key").write_text(key.hex() + "\n")
    (out / "receipt").write_text(f"worker {sha(args.worker)}\nsource {sha(manifest)}\n")
    for kind in ("fit", "risk"):
        ordered = list(jobs(args.panel, key, kind, settings))

        def one(job, kind=kind):
            reply = subprocess.check_output(
                [args.worker, args.airfoil], input=command(kind, job), text=True
            )
            verify(kind, job, reply.splitlines())
            return reply

        filename = out / (kind + ".tsv.gz")
        with (
            ThreadPoolExecutor(args.jobs) as pool,
            gzip.open(filename, "xt", compresslevel=5) as f,
        ):
            f.write(HEADER[kind].replace(" ", "\t") + "\n")
            for i, reply in enumerate(pool.map(one, ordered), 1):
                f.write(reply)
                if i % len(CASES) == 0:
                    print(kind, i, len(ordered), flush=True)
        print(sha(filename), filename.name, flush=True)
    if args.panel in ("dev", "validation"):
        select(out, args.panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--airfoil", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    run(parser.parse_args())
