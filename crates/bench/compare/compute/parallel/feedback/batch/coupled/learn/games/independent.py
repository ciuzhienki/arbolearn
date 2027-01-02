"""Rebuild each prediction and reaggregate the six contrasts in NumPy."""
# usage: OPENBLAS_NUM_THREADS=1 python3 -B independent.py ROOT OUTPUT

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jobs import menus
from smoke import predicted


def ensure(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(base, folder, panel):
    root = base / "games" / panel
    target = dict(menus(sorted(root.glob("panel-*.bin"))))
    by_method = defaultdict(dict)
    fit = base / "fit"
    error = 0.0
    count = 0
    with (folder / panel).open() as source:
        for j, line in enumerate((fit / "jobs").read_text().splitlines()):
            index, name, temp, rate, seed = line.split()
            job = (int(index), name, int(temp), float(rate), int(seed))
            key = (temp, name)
            ensure(job[0] == j and seed not in by_method[key], "fit order")
            model = np.fromfile(fit / "models" / (index + ".bin"), dtype="<f8")
            values = np.empty((128, 3, 7))
            for t in range(384):
                group, part = divmod(t, 48)
                phase, game = divmod(part, 16)
                row = next(source).split()
                ensure(tuple(map(int, row[:5])) == (j, t, group, game, phase), "order")
                out = np.array(row[5:], dtype=np.float64)
                check = predicted(model, job, target[group, game, phase])
                ensure(np.array_equal(out[4:], check[4:]), ("decision", panel, j, t))
                diff = np.max(np.abs(out[:4] - check[:4]))
                ensure(diff < 1e-10, ("numeric", panel, j, t, diff))
                error = max(error, diff)
                values[group * 16 + game, phase, :] = out
                count += 1
            by_method[key][seed] = values
        ensure(not source.read(), "unexpected scores")
    print("predictions", panel, count, error, flush=True)
    order = sorted(next(iter(by_method.values())))
    ensure(len(order) == 8 and len(by_method) == 56, "models")
    ensure(all(sorted(matrix) == order for matrix in by_method.values()), "seeds")
    return {
        key: np.stack([matrix[s] for s in order]) for key, matrix in by_method.items()
    }


def close(x, y):
    diff = np.max(np.abs(np.asarray(x) - np.asarray(y)))
    ensure(diff < 1e-12, ("aggregate", diff))
    return diff


def aggregate(first, second, noninferior):
    x = first.mean(axis=(0, 2))
    y = second.mean(axis=(0, 2))
    left, right = x[:, 0], y[:, 0]
    delta = right - left
    values = (
        1.01 * right + 1e-7 - left
        if noninferior
        else delta - np.maximum(1e-6, right * 0.02)
    )
    ordered = np.sort(values)
    severe = int(np.count_nonzero((-delta > 0.1 * right) & (-delta > 1e-5)))
    return {
        "low": ordered[46],
        "median": (ordered[63] + ordered[64]) / 2,
        "high": ordered[81],
        "mean": delta.mean(),
        "worst": -delta.min(),
        "tail": -np.sort(delta)[:13].mean(),
        "severe": severe,
        "mover": (x[:, 2] - y[:, 2]).mean(),
        "regret": (y[:, 3] - x[:, 3]).mean(),
        "different": np.mean(first[:, :, :, 4] != second[:, :, :, 4]),
    }


def run(base, folder):
    locks = json.loads((base / "select/locks.json").read_text())
    result = json.loads((folder / "summary.json").read_text())
    ok = defaultdict(list)
    risk = defaultdict(list)
    worst = 0.0
    for panel in ("a", "b"):
        values = read(base, folder, panel)
        for (temp, name), array in values.items():
            obs = result[panel][temp]["models"][name]
            fields = ["kl", "tv", "value", "regret", "changed", "best"]
            vector = array.mean(axis=(0, 1, 2))
            vector[5] = 1.0 - vector[5]
            worst = max(
                worst, close([obs[k] for k in fields], vector[[0, 1, 2, 3, 5, 6]])
            )
            worst = max(
                worst,
                close(
                    sorted(obs["seeds"]), sorted(array[:, :, :, 0].mean(axis=(1, 2)))
                ),
            )
        for temp in ("1", "2"):
            best, cap, paid, shared = locks[temp]
            matchups = [
                ("cap", best, cap),
                ("charged", best, paid),
                ("shared", best, shared),
                ("prior", "Mean4", "Prior"),
                ("noninferior", "Mean4", "Mean"),
                ("five", "Mean4", "Plain4"),
            ]
            for tag, left, right in matchups:
                obs = result[panel][temp]["contrasts"][tag]
                ensure((left, right) == (obs["left"], obs["right"]), "pair")
                calc = aggregate(
                    values[temp, left], values[temp, right], tag == "noninferior"
                )
                worst = max(worst, close([obs[k] for k in calc], list(calc.values())))
                ensure((calc["low"] > 0) == obs["positive"], "panel verdict")
                ok[temp, tag].append(calc["low"] > 0)
                risk[temp, tag].append(calc["severe"] / 128 <= 0.1)
    for key, flags in ok.items():
        t, tag = key
        ensure(
            result["both"][t][tag]
            == {"positive": all(flags), "risk_pass": all(risk[key])},
            "joint verdict",
        )
    print("aggregate error", worst, "paired verdicts", len(ok))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("folder", type=Path)
    opt = cli.parse_args()
    run(opt.base, opt.folder)
