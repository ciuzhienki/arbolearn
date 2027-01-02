"""Replay fixed batches in NumPy float64 with explicit Huber gradients and Adam."""

import argparse
import json
from pathlib import Path

import numpy as np


def layers(flat, inputs, hidden, actions):
    w, b, v, c = np.split(flat, [inputs * hidden, (inputs + 1) * hidden, -actions])
    return w.reshape(inputs, hidden), b, v.reshape(hidden, actions), c


def pack(blocks):
    return np.concatenate([a.reshape(-1) for a in blocks])


def forward(x, model):
    w, b, v, c = model
    hidden = np.maximum(0.0, x @ w + b)
    return hidden, hidden @ v + c


def gradient(x, action, labels, model):
    hidden, scores = forward(x, model)
    index = np.arange(len(labels)), action
    delta = scores[index] - labels
    linear = np.maximum(np.abs(delta) - 1.0, 0.0)
    loss = np.mean((delta**2 - linear**2) / 2)
    adjoint = np.zeros_like(scores)
    adjoint[index] = np.clip(delta, -1.0, 1.0) / len(labels)
    dw2 = hidden.T @ adjoint
    db2 = adjoint.sum(axis=0)
    inner = (adjoint @ model[2].T) * (hidden > 0)
    return loss, pack((x.T @ inner, inner.sum(axis=0), dw2, db2))


def replay(initial, *, configured=False):
    problem = initial["problem"]
    specs = problem["spec"]
    obs = np.array(problem["features"], dtype=np.float64)
    legal = problem["legal"]
    width = 1 + max(a for choices in legal for a in choices)
    if (
        specs["method"] not in ("double", "dqn", "returns")
        or len(problem["samples"]) != specs["batch"] * specs["steps"]
    ):
        raise ValueError("expected a full training trace")
    b1, b2, eps, rate = 0.9, 0.999, 1e-5, specs["rate"]
    if configured:
        b1, b2, eps, rate = map(float, np.float32([b1, b2, eps, rate]))
    online = np.array(initial["weights"], dtype=np.float64)
    target = online.copy()
    m, v = np.zeros_like(online), np.zeros_like(online)

    def model(flat):
        return layers(flat, obs.shape[1], specs["hidden"], width)

    losses = []
    for n in range(1, specs["steps"] + 1):
        stop = n * specs["batch"]
        samples = problem["samples"][stop - specs["batch"] : stop]
        states = [item["state"] for item in samples]
        actions = [item["action"] for item in samples]
        frozen = forward(obs, model(target))[1]
        future = (
            forward(obs, model(online))[1] if specs["method"] == "double" else frozen
        )
        labels = []
        for item in samples:
            if specs["method"] == "returns":
                labels.append(item["target"])
                continue
            reward = item["reward"]
            if item["discount"] != 0:
                child = item["next"]
                action = max(legal[child], key=future[child].__getitem__)
                reward += item["discount"] * frozen[child, action]
            labels.append(reward)
        value, g = gradient(obs[states], actions, np.array(labels), model(online))
        losses.append(value)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * np.square(g)
        direction = m / (1 - b1**n) / (np.sqrt(v / (1 - b2**n)) + eps)
        online -= rate * direction
        if n % specs["sync"] == 0:
            target = online.copy()
    q = forward(obs, model(online))[1]
    scores = [q[i, legal[i]] for i in problem["live"]]
    return np.array(losses), scores, online, target


def summarize(trace):
    losses, scores, online, target = replay(trace["rust"]["input"])
    for name, worker in trace.items():
        actual = worker["fit"]
        changes = sum(
            int(np.argmax(row) != np.argmax(ref))
            for row, ref in zip(actual["values"], scores, strict=True)
        )
        data = (
            ("loss", actual["losses"], losses),
            ("q", np.concatenate(actual["values"]), np.concatenate(scores)),
            ("online", worker["model"]["online"], online),
            ("target", worker["model"]["target"], target),
        )
        print(name, "moves", changes)
        for field, array, ref in data:
            a = np.array(array, dtype=np.float64)
            if a.shape != ref.shape or not (
                np.isfinite(a).all() and np.isfinite(ref).all()
            ):
                raise ValueError("incomplete trace")
            gap = np.abs(a - ref)
            print(field, "max", np.max(gap), "rms", np.sqrt(np.mean(gap**2)))
    if trace["rust"]["input"]["problem"]["spec"]["task"] == "inventory":
        print("inventory row 7 slot 2", scores[7][2])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("record", type=Path)
    args = cli.parse_args()
    summarize(json.loads(args.record.read_text()))
