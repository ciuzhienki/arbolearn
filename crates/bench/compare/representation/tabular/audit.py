"""Independently fit and score the supervised models on the exported folds."""

import argparse
import csv
import hashlib
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import linalg, optimize, special

SETS = {
    "iris": ("bezdekIris.data", 150, 4),
    "wine": ("wine.data", 178, 13),
    "airfoil": ("airfoil_self_noise.dat", 1503, 5),
}
SPLITS = [(name, "group") for name in SETS] + [("airfoil", "row")]
FOLDS = range(5)
CLUSTER = ("cluster", "accuracy")
LIMIT = {
    "accuracy": 2e-12,
    "log_loss": 1e-6,
    "brier": 1e-6,
    "rmse": 1e-10,
    "mae": 1e-10,
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs(folder):
    # Read the pinned digests without fetching the files.
    hashes = {}
    for line in Path(__file__).with_name("fetch.sh").read_text().splitlines():
        if line.startswith("fetch_input "):
            _, _, filename, digest = line.split()
            hashes[filename] = digest
    for task, (filename, n, width) in SETS.items():
        raw = (folder / filename).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == hashes[filename], filename)
        if task == "airfoil":
            rows = np.loadtxt(folder / filename)
            x, y = rows[:, :-1], rows[:, -1]
        elif task == "wine":
            rows = np.loadtxt(folder / filename, delimiter=",")
            x, y = rows[:, 1:], rows[:, 0].astype(int) - 1
        else:
            rows = np.loadtxt(folder / filename, dtype=str, delimiter=",")
            species = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
            x = rows[:, :-1].astype(float)
            y = np.array([species.index(v) for v in rows[:, -1]])
        require(x.shape == (n, width) and y.shape == (n,), task)
        yield task, (x, y)


def records(path, header):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == header.split(","), f"wrong columns in {path}")
        yield from reader


def assignments(path):
    partitions = defaultdict(list)
    for task, split, row, fold in records(path, "task,partition,row,fold"):
        require(int(fold) in FOLDS, f"invalid fold {fold}")
        partitions[task, split].append((int(row), int(fold)))
    require(set(partitions) == set(SPLITS), "missing or extra partitions")
    for (task, split), entries in partitions.items():
        order, folds = np.array(entries).T
        require(np.array_equal(np.sort(order), np.arange(SETS[task][1])), (task, split))
        partitions[task, split] = order, folds
    grouped = partitions["airfoil", "group"][0]
    require(np.array_equal(grouped, partitions["airfoil", "row"][0]), "new order")
    return partitions


def check_groups(task, split, x, folds):
    # Use exact feature tuples in shuffled order. Airfoil excludes frequency.
    keys = x[:, 1:] if task == "airfoil" else x
    _, first, ids, size = np.unique(
        keys, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    ids = ids.ravel()
    present = np.zeros((len(size), 5), dtype=bool)
    present[ids, folds] = True
    shared = present.sum(axis=1) > 1
    if split == "group":
        require(not shared.any(), f"{task} shares a group across folds")
        load = np.zeros(5, dtype=int)
        group_fold = np.empty(len(size), dtype=int)
        for group in np.lexsort((first, -size)):
            slot = load.argmin()
            group_fold[group] = slot
            load[slot] += size[group]
        expected = group_fold[ids]
    else:
        expected = np.arange(len(x)) % 5
    require(np.array_equal(folds, expected), f"{task} {split} assignment")
    print(
        f"{task} {split} test sizes {np.bincount(folds).tolist()} "
        f"keys {len(size)} shared keys {shared.sum()} shared rows {shared[ids].sum()}"
    )


def design(x, training):
    train = x[training]
    mean, sd = train.mean(axis=0), train.std(axis=0, ddof=0)
    sd[np.ptp(train, axis=0) == 0] = 0
    z = np.divide(x - mean, sd, out=np.zeros_like(x), where=sd > 0)
    require(np.max(np.abs(z[training].mean(axis=0))) < 1e-11, "training mean")
    require(np.max(np.abs(z[training].std(axis=0) - (sd > 0))) < 1e-11, "training sd")
    return np.column_stack((z, np.ones(len(x)))), mean, sd


def classification(a, y, b, test):
    # Unit ridge gives the full three-column objective a unique stationary point.
    labels = np.eye(3)[y]

    def gradient(flat):
        w = flat.reshape(a.shape[1], 3)
        errors = special.softmax(a @ w, axis=1) - labels
        return (a.T @ errors + w).ravel()

    result = optimize.root(gradient, np.zeros(3 * a.shape[1]), method="hybr", tol=1e-11)
    require(result.success, result.message)
    scores = b @ result.x.reshape(a.shape[1], 3)
    logp = special.log_softmax(scores, axis=1)
    majority = np.bincount(y, minlength=3).argmax()
    return np.linalg.norm(result.fun), {
        ("majority", "accuracy"): test == majority,
        ("logistic", "accuracy"): test == scores.argmax(axis=1),
        ("logistic", "log_loss"): -logp[np.arange(len(test)), test],
        ("logistic", "brier"): ((np.exp(logp) - np.eye(3)[test]) ** 2).sum(axis=1),
    }


def regression(a, y, b, test):
    # The identity block penalizes every coefficient, including the intercept.
    center, width = y.mean(), a.shape[1]
    x = np.vstack((a, np.eye(width)))
    target = np.concatenate((y - center, np.zeros(width)))
    w, _, rank, _ = linalg.lstsq(x, target, lapack_driver="gelsd")
    require(rank == width, "rank deficient augmented design")
    losses = {}
    for name, pred in (("mean", center), ("linear", center + b @ w)):
        losses[name, "rmse"] = (pred - test) ** 2
        losses[name, "mae"] = np.abs(pred - test)
    return np.linalg.norm(x.T @ (x @ w - target)), losses


def aggregate(rows, metric):
    mean = float(rows.mean())
    return math.sqrt(mean) if metric == "rmse" else mean


def compare(task, split, sizes, scores, losses, failures, worst):
    """Pool raw row losses separately from the rounded scores printed by Rust."""
    if task != "airfoil":
        losses[CLUSTER] = []
    counts = [*sizes, sum(sizes)]
    for (model, metric), samples in losses.items():
        columns = [*samples, np.concatenate(samples)] if samples else []
        parts = []
        for i, fold in enumerate([*FOLDS, "all"]):
            index = task, split, str(fold), model, metric
            n, observed = scores.pop(index)
            require(n == counts[i], ("wrong row count", index))
            if metric == "accuracy":
                exact = round(n * observed) / n
                require(0 <= observed <= 1 and abs(observed - exact) <= 2e-12, index)
            if fold == "all":
                pooled = math.fsum(parts) / n
                if metric == "rmse":
                    pooled = math.sqrt(pooled)
                if abs(observed - pooled) > 2e-12:
                    failures.append((index, "pooled", observed, pooled))
            else:
                parts.append(n * (observed**2 if metric == "rmse" else observed))
            if not columns:
                continue
            expected = aggregate(columns[i], metric)
            error = abs(observed - expected)
            worst[model, metric] = max(worst[model, metric], error)
            if not error <= LIMIT[metric]:
                failures.append((index, "reference", observed, expected))


def check(data, folds_path, scores_path, details):
    datasets = dict(inputs(data))
    splits = assignments(folds_path)
    scores = {}
    header = "task,partition,fold,rows,model,metric,value"
    for task, split, fold, n, method, metric, value in records(scores_path, header):
        key = task, split, fold, method, metric
        require(key not in scores and math.isfinite(float(value)), ("bad score", key))
        scores[key] = int(n), float(value)

    failures, residuals = [], []
    worst = defaultdict(float)
    for task, split in SPLITS:
        order, folds = splits[task, split]
        x, y = (column[order] for column in datasets[task])
        check_groups(task, split, x, folds)
        fit = regression if task == "airfoil" else classification
        if details:
            # Deliberately leak test features only into this diagnostic fit.
            global_z = design(x, slice(None))[0]
            field = (
                ("linear", "rmse") if task == "airfoil" else ("logistic", "log_loss")
            )
        losses = defaultdict(list)
        for fold in FOLDS:
            train, test = folds != fold, folds == fold
            z, mean, sd = design(x, train)
            residual, values = fit(z[train], y[train], z[test], y[test])
            residuals.append(residual)
            if not residual <= 1e-8:
                failures.append((task, split, fold, "reference residual", residual))
            if details:
                print(task, split, fold, "train", train.sum(), "residual", residual)
                print("mean", mean.tolist(), "sd", sd.tolist())
                if task == "airfoil":
                    print("response mean", y[train].mean())
                _, alternate = fit(global_z[train], y[train], global_z[test], y[test])
                observed = aggregate(values[field], field[1])
                other = aggregate(alternate[field], field[1])
                print("global scaling", field[1], "abs delta", abs(observed - other))
            for key, rows in values.items():
                losses[key].append(rows)
        compare(task, split, np.bincount(folds), scores, losses, failures, worst)
    require(not scores, ("unexpected scores", list(scores)))
    print("Largest reference residual", f"{max(residuals):.3g}")
    for (model, metric), error in worst.items():
        print(model, metric, "largest absolute difference", f"{error:.3g}")
    for issue in failures:
        print(issue, file=sys.stderr)
    require(not failures, f"{len(failures)} numerical failures")
    print("Checked 96 reference scores and 12 cluster accuracy counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory with the three UCI files")
    parser.add_argument("folds", type=Path, help="CSV from tabular DIR --folds")
    parser.add_argument("scores", type=Path, help="CSV from tabular DIR")
    parser.add_argument("--details", action="store_true", help="show training moments")
    args = parser.parse_args()
    check(args.data, args.folds, args.scores, args.details)
