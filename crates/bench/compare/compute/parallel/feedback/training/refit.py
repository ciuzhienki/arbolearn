"""Refit the sparse regressions by QR. Check all students on regenerated test rows."""
# usage: OPENBLAS_NUM_THREADS=1 python3 -B refit.py PANELS EXECUTABLE AIRFOIL

import argparse
import csv
import gzip
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import schedule as s
from build import sha


def data(worker, air, panel, seed, task):
    text = subprocess.check_output(
        [worker, air], input=f"dump {panel} {seed} {task}\n".encode("ascii")
    )
    rows = np.loadtxt(io.BytesIO(text.replace(b",", b" ")), usecols=range(3, 20))
    n = s.WIDTH[task]
    rows = rows.reshape(576, n, -1)
    s.check(
        np.array_equal(rows[:, 0, 0], np.repeat([0, 1], [512, 64])),
        "train and test split",
    )
    s.check(np.array_equal(rows[:, 0, 1], np.r_[0:512, 0:64]), "menu IDs")
    s.check((rows[:, :, 2] == np.arange(n)).all(), "action IDs")
    ids = rows[:, :, 3].astype(int)
    observed = set()
    if task == "airfoil":
        train = set(ids[:512].ravel())
        test = set(ids[512:].ravel())
        s.check(train.isdisjoint(test), "reused Airfoil readings")
        observed = train | test
    p = rows[:, :, 5]
    p = p / p.sum(axis=1, keepdims=True)
    floor = rows[:, :, 6] / rows[:, :, 7]
    x = rows[:, :, 8] / rows[:, :, 7]
    features = rows[:, :, 9:]
    mask = rows[:, :, 4]
    return p, x, floor, mask, features, observed


def direct(p, x, floor, mask, features, ridge):
    inclusion = 1 - (1 - p / (floor + (1 - floor) * p)) ** 4
    weights = mask * p * x / inclusion
    # Eliminate one free intercept per menu, then append a ridge block.
    table = np.concatenate((features, np.log(x)[:, :, None]), axis=2)
    center = np.einsum("ij,ijk->ik", weights, table) / weights.sum(axis=1)[:, None]
    rows = (np.sqrt(weights)[:, :, None] * (table - center[:, None, :]))[mask == 1]
    n = features.shape[-1]
    design = np.vstack((rows[:, :-1], np.sqrt(ridge) * np.eye(n)))
    rhs = np.r_[rows[:, -1], np.zeros(n)]
    theta, _, rank, _ = lstsq(design, rhs, lapack_driver="gelsy")
    s.check(rank == n, "rank")
    return theta * min(1.0, 8 / max(np.linalg.norm(theta), 1e-100))


def run(root, worker, air):
    s.check(sha(air) == s.AIRFOIL, "data")
    examples = 0
    worst = weight = 0.0
    seen = set()
    for index, panel in enumerate(s.PANELS):
        folder = root / panel
        key = s.read_key(panel, folder / "key")
        chosen = {t: s.seed(key, "fit", t, 0) for t in s.CASES}
        groups = {t: [] for t in s.CASES}
        with gzip.open(folder / "fit.tsv.gz", "rt") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                task = row["task"]
                if row["seed"] == str(chosen[task]) and row["step"] == "512":
                    groups[task].append(row)
        for task, rows in groups.items():
            p, x, floor, mask, features, ids = data(
                worker, air, index, chosen[task], task
            )
            s.check(seen.isdisjoint(ids), "panel overlap")
            seen.update(ids)
            # Work in extended precision to avoid the Rust loss implementation.
            prior = p[512:].astype(np.longdouble)
            teacher = prior * x[512:]
            teacher /= teacher.sum(axis=1, keepdims=True)
            s.check({r["method"] for r in rows} == set(s.METHODS), "missing model")
            for row in rows:
                method = row["method"]
                theta = np.fromstring(row["theta"], sep=",")
                if method in ("logfit", "temperature"):
                    design = (
                        np.log(p)[:, :, None] if method == "temperature" else features
                    )
                    ref = direct(
                        p[:512],
                        x[:512],
                        floor[:512],
                        mask[:512],
                        design[:512],
                        float(row["rate"]),
                    )
                    weight = max(weight, float(np.max(np.abs(ref - theta[: len(ref)]))))
                    s.check(float(row["paid"]) == mask.sum(), "charge")
                if method == "temperature":
                    prob = prior ** (1 + theta[0])
                else:
                    prob = prior * np.exp(features[512:].astype(np.longdouble) @ theta)
                prob /= prob.sum(axis=1, keepdims=True)
                kl = np.mean(np.sum(teacher * np.log(teacher / prob), axis=1))
                tv = np.mean(np.sum(np.abs(teacher - prob), axis=1)) / 2
                gap = np.mean(np.sum((teacher - prob) * x[512:], axis=1))
                for field, value in (("kl", kl), ("tv", tv), ("gap", gap)):
                    worst = max(worst, abs(float(value) - float(row[field])))
                examples += 1
    s.check(worst < 1e-12 and weight < 1e-7, "numerical mismatch")
    print(
        "final fits",
        examples,
        "max endpoint error",
        worst,
        "max coefficient error",
        weight,
        "distinct readings",
        len(seen),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("airfoil", type=Path)
    args = parser.parse_args()
    run(args.panels, args.worker, args.airfoil)
