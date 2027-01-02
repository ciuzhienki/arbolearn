"""Second replay using extended precision, homogeneous coordinates, and sparse residual sums."""

import numpy as np

L = np.longdouble


def learn(header):
    problem = header["problem"]
    spec = problem["spec"]
    features = problem["features"]
    legal = problem["legal"]
    samples = problem["samples"]
    method = spec["method"]
    steps = int(spec["steps"])
    batch = int(spec["batch"])
    sync = int(spec["sync"])
    hidden = int(spec["hidden"])
    actions = max(a for row in legal for a in row) + 1
    inputs = len(features[0])
    xs = [np.append(np.asarray(x, np.float32).astype(L), L(1)) for x in features]
    weights = np.asarray(header["weights"], np.float32).astype(L)
    cuts = np.cumsum([inputs * hidden, hidden, hidden * actions])
    w, b, v, c = np.split(weights, cuts)
    first = np.vstack((w.reshape(inputs, hidden), b))
    second = np.vstack((v.reshape(hidden, actions), c))
    online = [first.copy(), second.copy()]
    target = [first.copy(), second.copy()]
    mean = [np.zeros_like(p) for p in online]
    square = [np.zeros_like(p) for p in online]
    beta1, beta2, epsilon, rate = [
        L(np.float32(z)) for z in (0.9, 0.999, 1e-5, spec["rate"])
    ]
    one = L(1)
    half = L(0.5)

    def forward(params, state):
        pre = xs[state] @ params[0]
        h = np.append(np.maximum(pre, L(0)), one)
        return pre, h, h @ params[1]

    def goal(sample):
        if method == "returns":
            return L(sample["target"])
        reward = L(sample["reward"])
        discount = L(sample["discount"])
        if discount == 0:
            return reward
        state = sample["next"]
        frozen_q = forward(target, state)[2]
        if method == "double":
            chooser = forward(online, state)[2]
        elif method == "dqn":
            chooser = frozen_q
        else:
            raise ValueError("unknown method")
        choices = legal[state]
        action = choices[int(np.argmax(chooser[choices]))]
        return reward + discount * frozen_q[action]

    losses = np.zeros(steps, dtype=L)
    for index in range(steps):
        group = samples[index * batch : (index + 1) * batch]
        if len(group) != batch:
            raise ValueError("insufficient samples")
        residuals = {}
        cache = {}
        total = L(0)
        for sample in group:
            state = sample["state"]
            action = sample["action"]
            if state not in cache:
                cache[state] = forward(online, state)
            error = cache[state][2][action] - goal(sample)
            size = abs(error)
            total += half * error * error if size <= one else size - half
            key = (state, action)
            residuals[key] = residuals.get(key, L(0)) + np.clip(error, -one, one)
        losses[index] = total / L(batch)
        grad = [np.zeros_like(p) for p in online]
        for (state, action), residual in residuals.items():
            pre, h, _ = cache[state]
            scale = residual / L(batch)
            grad[1][:, action] += scale * h
            delta = scale * online[1][:-1, action] * (pre > 0)
            grad[0] += np.outer(xs[state], delta)
        step = index + 1
        correction1 = one - beta1**step
        correction2 = one - beta2**step
        for i, g in enumerate(grad):
            mean[i] = beta1 * mean[i] + (one - beta1) * g
            square[i] = beta2 * square[i] + (one - beta2) * g * g
            online[i] -= (
                rate
                * (mean[i] / correction1)
                / (np.sqrt(square[i] / correction2) + epsilon)
            )
        if step % sync == 0:
            target = [p.copy() for p in online]

    def flatten(params):
        a, z = params
        return np.concatenate((a[:-1].ravel(), a[-1], z[:-1].ravel(), z[-1]))

    qs = [forward(online, s)[2][legal[s]].copy() for s in problem["live"]]
    return losses, qs, flatten(online), flatten(target)


def audit(root, phase, *, gpu=False):
    import gzip
    import json
    import math
    from collections import Counter, defaultdict
    from statistics import median

    from reference import replay

    if np.finfo(L).nmant < 63:
        raise ValueError("longdouble has insufficient precision")
    report = root / phase / "review.json" if gpu else root / f"{phase}.json"
    saved = json.loads(report.read_text())
    engines = ("graph",) if gpu else ("burn", "schedule")
    cases = Counter()
    flags = Counter()
    highest = np.zeros(4, dtype=L)
    paired = defaultdict(list)
    for tag, expected in sorted(saved.items()):
        if gpu:
            workers = {}
            for arm in ("base", "wider"):
                with gzip.open(root / phase / f"{tag}-{arm}.json.gz", "rt") as stream:
                    workers[arm + "-graph"] = json.load(stream)
            details = {k + "-graph": v for k, v in expected["results"].items()}
        else:
            with gzip.open(root / phase / f"{tag}.json.gz", "rt") as stream:
                workers = json.load(stream)
            details = expected["rows"]
        header = workers["base-" + engines[0]]["header"]
        check = learn(header)
        other = replay(header, configured=True)
        for i, (a, b) in enumerate(zip(check, other, strict=True)):
            if i == 1:
                a, b = np.concatenate(a), np.concatenate(b)
            gap = np.max(np.abs(a - b))
            if not np.isfinite(gap) or gap > 1e-9:
                raise ValueError((tag, "independent discrepancy", i, float(gap)))
            highest[i] = max(highest[i], gap)
        losses, qs, trained, frozen = check
        estimates = {}
        for arm, record in workers.items():
            actual = record["fit"]
            scores = actual["values"]
            moves = [int(np.argmax(q)) for q in scores]
            wrong = [i for i, q in enumerate(qs) if moves[i] != np.argmax(q)]
            info = details[arm]
            if wrong != info["disagreements"] or moves != info["moves"]:
                raise ValueError((tag, arm, "different actions"))
            flags[arm, "wrong"] += len(wrong)
            estimates[arm] = {"warm": median(actual["times_ns"])}
            for field, measured, truth in (
                ("q", np.concatenate(scores), np.concatenate(qs)),
                ("loss", actual["losses"], losses),
                ("online", record["model"]["online"], trained),
                ("target", record["model"]["target"], frozen),
            ):
                difference = np.abs(truth - measured)
                rmse = np.sqrt(np.sum(difference**2) / difference.size)
                estimates[arm][field] = float(rmse)
                if field == "q":
                    flags[arm, "over"] += int(difference.max() > 0.001)
                if (
                    abs(info[field] - rmse) > 1e-10
                    or abs(info[field + "_max"] - difference.max()) > 1e-9
                ):
                    raise ValueError((tag, arm, field, "inconsistent summary"))
        for engine in engines:
            for name in ("q", "online", "warm"):
                baseline = estimates["base-" + engine][name]
                candidate = estimates["wider-" + engine][name]
                paired[engine, name, tag.split("-")[0]].append(
                    max(candidate, 1e-15) / max(baseline, 1e-15)
                )
        cases[header["problem"]["spec"]["method"]] += 1
        if len(cases) == 3 and tag.endswith("-11"):
            print(phase, tag, flush=True)
    print("replays", sum(cases.values()), cases, "max gaps", highest.tolist())
    print("independent flags", dict(flags))
    for engine in engines:
        for name in ("q", "online", "warm"):
            stats = []
            for (key, kind, _), ratios in paired.items():
                if (key, kind) == (engine, name):
                    if len(ratios) != 12 and gpu and phase == "development":
                        continue
                    if len(ratios) != 12:
                        raise ValueError("incomplete grid")
                    stats.append(math.prod(ratios) ** (1 / 12))
            stats.sort()
            if phase in ("a", "b"):
                if len(stats) != (12 if gpu else 24):
                    raise ValueError("missing seeds")
                rank = 2 if gpu else 5
                print(engine, name, median(stats), stats[rank - 1], stats[-rank])


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phases", nargs="+")
    parser.add_argument("--gpu", action="store_true")
    options = parser.parse_args()
    for panel in options.phases:
        audit(options.root, panel, gpu=options.gpu)
