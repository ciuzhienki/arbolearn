"""Rebuild a complete short training pass and reevaluate serialized weights."""
# usage: python3 -B smoke.py ROOT RUN

import argparse
import math
from pathlib import Path

import numpy as np

from jobs import (
    BOUNDS,
    FULL,
    Stream,
    check,
    data,
    key,
    menus,
    outcomes,
    plan,
    schedule,
    streams,
)
from reference import masses, raw, uniform


def features(rows, name):
    x = np.array([v[5:] for v in rows])
    if name == "Context4":
        x[:, 9:23] = 0
    if name == "Plain4":
        x[:, 0] *= 2
        x[:, 1] **= 2
        x[:, 2:4] = 0
        x[:, 6:-1] = 0
    return x


def init(value):
    rng = Stream(value)
    return np.array(
        [(2 * uniform(rng) - 1) / math.sqrt(24) for _ in range(768)] + [0.0] * 32
    )


def refit(job, examples):
    _, name, beta, rate, s = job
    if name in ("Prior", "Power"):
        return np.array([rate])
    start, calls = streams(s, len(examples))
    model = init(start)
    first = np.zeros_like(model)
    second = first.copy()
    grad = first.copy()
    steps = credits = active = 0
    ridge = name.endswith("Ridge")
    design = [np.sqrt(rate) * np.eye(23)] if ridge else []
    labels = [np.zeros(23)] if ridge else []
    for row, (idx, base, *other) in enumerate(calls):
        rows = examples[idx][1]
        c = [x[1] for x in rows]
        lo, hi = BOUNDS[beta]
        slots, ends, limits = plan((c, 4, lo, hi, (), ()), Stream(base))
        if name in FULL:
            slots = list(range(len(c)))
        if name.startswith("Quota"):
            credits += len(slots)
            slots = []
            if credits >= len(c):
                credits -= len(c)
                slots = list(range(len(c)))
        if name.startswith("Top"):
            slots = sorted(range(len(c)), key=lambda j: -c[j])[: len(slots)]
        if slots:
            y = [lo] * len(c)
            for j in slots:
                y[j] = rows[j][beta + 2]
            inputs = features([rows[j] for j in slots], name)
            if ridge:
                w = np.asarray(masses(c, beta, slots, 4 if name == "Ridge" else 0))
                target = np.array([y[j] for j in slots])
                w *= target
                w /= w.sum()
                design.append((inputs - w @ inputs)[:, :-1] * np.sqrt(w)[:, None])
                labels.append((np.log(target) - w @ np.log(target)) * np.sqrt(w))
                continue
            active += 1
            hidden = np.maximum(0.0, inputs @ model[:768].reshape((24, 32)))
            score = np.tanh(hidden @ model[768:])
            m = [lo] * len(c)
            for j, v in zip(slots, score, strict=True):
                m[j] = round(2**24 * math.exp(beta * float(v)))
            g = raw(name, beta, (c, 4, lo, hi, m, y), (slots, ends, limits), other)
            delta = beta * (1 - score**2) * np.asarray(g)
            grad[768:] += hidden.T @ delta
            grad[:768] += (
                inputs.T @ ((hidden > 0) * np.outer(delta, model[768:]))
            ).ravel()
        if row % 8 == 7 and active:
            steps += 1
            first = 0.9 * first + 0.1 * (grad / 8)
            second = 0.999 * second + 0.001 * (grad / 8) ** 2
            model -= (
                rate
                * (first / (1 - 0.9**steps))
                / (np.sqrt(second / (1 - 0.999**steps)) + 1e-8)
            )
            grad.fill(0)
            active = 0
    if ridge:
        coef, *_ = np.linalg.lstsq(
            np.concatenate(design), np.concatenate(labels), rcond=None
        )
        return np.r_[coef, 0.0]
    return model


def predicted(model, job, rows):
    _, name, beta, _, _ = job
    c = np.array([r[1] for r in rows], dtype=float)
    x = np.array([r[beta + 2] for r in rows])
    q = np.array([r[2] for r in rows]) * 1e-9
    if len(model) == 1:
        p = c ** model[0]
    elif len(model) == 24:
        p = c * np.exp(features(rows, name) @ model)
    else:
        h = np.maximum(0.0, features(rows, name) @ model[:768].reshape((24, 32)))
        p = c * np.rint(2**24 * np.exp(beta * np.tanh(h @ model[768:])))
    p /= p.sum()
    target = c * x
    target /= target.sum()
    j = np.argmax(p)
    return (
        target @ np.log(target / p),
        np.abs(p - target).sum() / 2,
        p @ q,
        q.max() - q[j],
        rows[j][0],
        int(j == np.argmax(c)),
        int(q[j] == q.max()),
    )


def run(root, folder):
    train, test = data(root, "smoke")
    examples = list(menus(train))
    targets = dict(menus(test))
    jobs = schedule("smoke", key("smoke", root.parent / "smoke.seed"), root)
    models = {}
    failures = []
    for job in jobs:
        j, name, beta, _, _ = job
        model = np.fromfile(folder / "models" / f"{j}.bin", dtype="<f8")
        other = refit(job, examples)
        err = np.max(np.abs(other - model))
        print(beta, name, err, flush=True)
        if not err < 1e-8:
            failures.append((beta, name, float(err)))
        models[j] = model
    worst = 0.0
    for job, index, observed in outcomes(folder / "evaluation", jobs, test):
        result = predicted(models[job[0]], job, targets[index])
        check(observed[4:] == result[4:], ("decision", job, index))
        worst = max(
            worst, *[abs(a - b) for a, b in zip(observed[:4], result[:4], strict=True)]
        )
    print("predictions", len(jobs) * len(targets), worst)
    check(worst < 1e-10 and not failures, ("smoke test", failures, worst))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    run(args.root, args.folder)
