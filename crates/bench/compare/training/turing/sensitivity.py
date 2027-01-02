"""Reconstruct branch differences and intervene once in a float64 replay."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from accuracy import require
from reference import forward, gradient, layers, pack, replay


def forced_gradient(batch, actions, labels, model, mask, unit, enabled):
    # Extend just this ReLU branch as a fixed affine map on these rows.
    w, b, v, c = model
    affine = batch @ w + b
    gate = affine > 0
    gate[mask, unit] = enabled
    hidden = gate * affine
    raw = hidden @ v + c
    index = np.arange(len(actions)), actions
    delta = raw[index] - labels
    outer = np.zeros_like(raw)
    outer[index] = np.clip(delta, -1, 1) / len(delta)
    inner = (outer @ v.T) * gate
    return pack((batch.T @ inner, inner.sum(0), hidden.T @ outer, outer.sum(0)))


class Experiment:
    def __init__(self, header):
        data = header["problem"]
        spec = data["spec"]
        self.settings = spec
        self.start = np.array(header["weights"], dtype=float)
        self.x = np.array(data["features"], dtype=float)
        self.legal = data["legal"]
        self.live = data["live"]
        self.output = max(a for row in self.legal for a in row) + 1
        self.batches = np.asarray(data["samples"]).reshape(spec["steps"], spec["batch"])

    def model(self, parameters):
        return layers(parameters, self.x.shape[1], self.settings["hidden"], self.output)

    def q(self, parameters):
        values = forward(self.x, self.model(parameters))[1]
        return np.concatenate([values[i, self.legal[i]] for i in self.live])

    def targets(self, samples, online, fixed, change=None):
        if self.settings["method"] == "returns":
            return np.array([item["target"] for item in samples])
        future = forward(self.x, self.model(fixed))[1]
        double = self.settings["method"] == "double"
        selector = forward(self.x, self.model(online))[1] if double else future
        values = []
        for item in samples:
            value = item["reward"]
            if item["discount"] != 0:
                child = item["next"]
                choice = max(self.legal[child], key=selector[child].__getitem__)
                if change and child == change["state"]:
                    choice = change["worker"]
                value += item["discount"] * future[child, choice]
            values.append(value)
        return np.array(values)

    def simulate(self, change=None):
        spec = self.settings
        b1, b2, eps, rate = map(float, np.float32([0.9, 0.999, 1e-5, spec["rate"]]))
        path = [self.start]
        m = v = np.zeros_like(self.start)
        for t, samples in enumerate(self.batches):
            step = t + 1
            states = np.array([row["state"] for row in samples])
            actions = [row["action"] for row in samples]
            fixed = path[t - t % spec["sync"]]
            at = change if change and change["step"] == step else None
            flip = at and at["type"] == "argmax"
            labels = self.targets(samples, path[t], fixed, at if flip else None)
            batch = self.x[states]
            model = self.model(path[t])
            if at and not flip:
                g = forced_gradient(
                    batch,
                    actions,
                    labels,
                    model,
                    states == at["state"],
                    at["unit"],
                    at["worker"] > 0,
                )
            else:
                g = gradient(batch, actions, labels, model)[1]
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * np.square(g)
            direction = m / (1 - b1**step) / (np.sqrt(v / (1 - b2**step)) + eps)
            path.append(path[t] - rate * direction)
        return np.asarray(path)

    def branches(self, measured, oracle):
        for t, samples in enumerate(self.batches):
            current = [self.model(p[t]) for p in (measured, oracle)]
            states = sorted({row["state"] for row in samples})
            left, right = (self.x[states] @ w + b for w, b, _, _ in current)
            for row, unit in np.argwhere((left > 0) != (right > 0)):
                yield {
                    "type": "relu",
                    "step": t + 1,
                    "state": states[row],
                    "unit": int(unit),
                    "worker": float(left[row, unit]),
                    "reference": float(right[row, unit]),
                }
            if self.settings["method"] != "double":
                continue
            children = {s["next"] for s in samples if s["discount"]}
            actual, expected = (forward(self.x, p)[1] for p in current)
            for i in sorted(children):
                a, b = (
                    max(self.legal[i], key=row[i].__getitem__)
                    for row in (actual, expected)
                )
                if a != b:
                    yield {
                        "type": "argmax",
                        "step": t + 1,
                        "state": i,
                        "worker": a,
                        "reference": b,
                        "worker_gap": float(actual[i, a] - actual[i, b]),
                        "reference_gap": float(expected[i, b] - expected[i, a]),
                    }


def effect(experiment, oracle, measured, change):
    counter = experiment.simulate(change)
    step = change["step"]
    record = {"branch": change}
    for name, original, actual, perturbed in (
        ("update", oracle[step], measured[step], counter[step]),
        ("weights", oracle[-1], measured[-1], counter[-1]),
        ("scores", *(experiment.q(path[-1]) for path in (oracle, measured, counter))),
    ):
        diff, prediction = actual - original, perturbed - original
        size = np.linalg.norm(diff)
        other = np.linalg.norm(prediction)
        record[name] = {
            "observed": float(size),
            "forced": float(other),
            "residual": float(np.linalg.norm(diff - prediction) / size)
            if size
            else None,
            "cosine": float(diff @ prediction / (size * other))
            if size and other
            else None,
        }
    return record


def inspect(record, path, losses):
    header = record["header"]
    exp = Experiment(header)
    oracle = exp.simulate()
    expected_losses, scores, online, _ = replay(header, configured=True)
    require(np.array_equal(online, oracle[-1]), "did not recover unmodified reference")
    require(np.array_equal(path[0], oracle[0]), "different start")
    require(
        np.array_equal(path[-1], record["model"]["online"]), "different final model"
    )
    require(np.array_equal(losses, record["fit"]["losses"]), "different trace")
    require(np.array_equal(exp.q(oracle[-1]), np.concatenate(scores)), "wrong readout")
    gaps = np.max(np.abs(oracle - path), axis=1)
    loss_gaps = np.abs(losses - expected_losses)

    def crosses(series, value, offset):
        found = np.flatnonzero(series > value)
        return int(found[0]) + offset if len(found) else None

    worker_q = np.concatenate(record["fit"]["values"])
    events = list(exp.branches(path, oracle))
    effects = []
    for kind in ("relu", "argmax"):
        branch = next((e for e in events if e["type"] == kind), None)
        if branch:
            step = branch["step"]
            branch.update(before=float(gaps[step - 1]), after=float(gaps[step]))
            effects.append(effect(exp, oracle, path, branch))
    return {
        "method": exp.settings["method"],
        "events": events,
        "effects": effects,
        "weight_thresholds": [crosses(gaps, x, 0) for x in (1e-4, 1e-3)],
        "loss_thresholds": [crosses(loss_gaps, x, 1) for x in (1e-5, 1e-4)],
        "final_q": float(np.max(abs(worker_q - np.concatenate(scores)))),
        "readout": float(np.max(abs(worker_q - exp.q(path[-1])))),
    }


def panel(root, gpu):
    folder = root / ("branch-cuda" if gpu else "branch-cpu")
    result = {}
    for name in ("10-04",) if gpu else ("01-04", "17-10", "02-04"):
        for arm in ("base", "wider"):
            tag = f"{name}-{arm}"
            source = (
                root / "graphics/b" / (tag + ".json.gz")
                if gpu
                else root / "b" / (name + ".json.gz")
            )
            with gzip.open(source, "rt") as stream:
                record = json.load(stream)
            if not gpu:
                record = record[arm + "-burn"]
            with np.load(folder / (tag + ".npz"), allow_pickle=False) as arrays:
                row = inspect(record, arrays["path"].astype(float), arrays["losses"])
            result[tag] = row
            print(
                tag,
                row["weight_thresholds"],
                row["final_q"],
                row["readout"],
                len(row["events"]),
            )
            for entry in row["effects"]:
                print(entry["branch"], entry["scores"])
    print(len(result), "checked")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--gpu", action="store_true")
    args = cli.parse_args()
    result = panel(args.archive, args.gpu)
    folder = args.archive / ("branch-cuda" if args.gpu else "branch-cpu")
    (folder / "analysis.json").write_text(json.dumps(result, allow_nan=False, indent=2))
