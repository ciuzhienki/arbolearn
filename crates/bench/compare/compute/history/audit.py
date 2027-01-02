"""Rebuild the audit subset from raw snapshots using explicit offline coefficients."""

import itertools
import math
import struct

from oracle import CONTEXTS
from records import AVERAGES, SINGLES, require

PAIRS = tuple(itertools.combinations(range(3), 2))


def coefficients(checkpoints):
    result = {"uniform": [1.0] * 9}
    for alpha in (0.25, 0.5):
        result[f"ema{int(100 * alpha)}"] = [
            (1 if i == 0 else alpha) * (1 - alpha) ** (8 - i) for i in range(9)
        ]
    for tail in (2, 3, 5, 7):
        result[f"swa{tail}"] = [0.0] * (9 - tail) + [1.0] * tail

    start = 0
    previous = None
    changes = 0.0
    confidence = [1.0, 1.0]
    surprise = [1.0, 1.0]
    windows = []
    jumps = 0
    for i, scores in enumerate(checkpoints):
        # Ignore every score outside the training contexts.
        orders = [
            scores[s + a] >= scores[s + b] for s in range(0, 90, 3) for a, b in PAIRS
        ]
        if previous is not None:
            fraction = sum(a != b for a, b in zip(previous, orders, strict=True)) / len(
                orders
            )
            if i >= 2 and fraction > changes / (i - 1):
                start = i
            changes += fraction
        windows.append(i - start + 1)
        previous = orders
        if i < 2:
            continue
        total = adjusted = 0.0
        for s in range(0, 90, 3):
            a, b, _ = sorted(range(s, s + 3), key=scores.__getitem__, reverse=True)
            earlier = [q[a] - q[b] for q in checkpoints[:i]]
            mean = math.fsum(earlier) / i
            variance = math.fsum((gap - mean) ** 2 for gap in earlier) / (i - 1)
            gap = scores[a] - scores[b]
            squared = gap**2
            if variance + squared:
                jumps += variance == 0 and gap != mean and gap != 0
                total += squared / (variance + squared)
                adjusted += squared / (variance + squared + (gap - mean) ** 2)
        confidence.append(total / 30)
        surprise.append(adjusted / 30)
    result["surprise"] = surprise
    result["confidence"] = confidence
    result["neutral"] = [0.5, 0.5, *confidence[2:]]
    result["stable"] = [0.0] * start + [1.0] * (9 - start)
    return result, windows, jumps


def project(w, rows):
    predictions = []
    for row in range(rows):
        x = CONTEXTS[row // 6] / 8 - 1
        t = row // 2 % 3 - 1
        s = 2 * (row % 2) - 1
        hidden = [
            max(0.0, w[96 + i] + x * w[i] + t * w[32 + i] + s * w[64 + i])
            for i in range(32)
        ]
        for a in range(3):
            q = w[224 + a]
            for i, value in enumerate(hidden):
                q += w[128 + 32 * a + i] * value
            predictions.append(q)
    layout = struct.Struct(f"<{len(predictions)}f")
    return layout.unpack(layout.pack(*predictions))


def mix(models, masses):
    total = math.fsum(masses)
    return [
        math.fsum(a * b for a, b in zip(column, masses, strict=True)) / total
        for column in zip(*models, strict=True)
    ]


def verify(fit):
    snapshots = [fit.scores[name] for name in SINGLES]
    mixtures, windows, jumps = coefficients(snapshots)
    require(list(fit.probes[::3]) == windows, "stable resets")
    for i, name in enumerate(("confidence", "surprise"), 1):
        require(
            all(
                math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                for a, b in zip(fit.probes[i::3], mixtures[name], strict=True)
            ),
            f"{name} probe weights",
        )
    info = (
        windows[-1],
        windows.count(1) - 1,
        jumps,
        math.fsum(mixtures["confidence"][2:]) / 7,
        math.fsum(mixtures["surprise"][2:]) / 7,
    )
    if not fit.models:
        return info
    for weights, expected in zip(fit.models, snapshots, strict=True):
        require(project(weights, fit.job.rows) == expected, "snapshot mismatch")
    for name in AVERAGES:
        actual = project(mix(fit.models, mixtures[name]), fit.job.rows)
        expected = fit.scores[name]
        require(
            all(
                math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
                for a, b in zip(actual, expected, strict=True)
            ),
            f"{name} prediction mismatch",
        )
        for s in range(0, len(actual), 3):
            actions = range(s, s + 3)
            require(
                max(actions, key=actual.__getitem__)
                == max(actions, key=expected.__getitem__),
                f"{name} decision mismatch",
            )
    return info
