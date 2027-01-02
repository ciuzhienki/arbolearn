"""Choose between frozen checkpoints using only sampled validation transitions."""

import math
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))

from training.quality.refresh.decisions.review import decisions
from training.quality.refresh.periods.review import GAMMA, model
from training.quality.refresh.review import require

DRAWS = 8


def labels(task, seed):
    """Sample first. Only the empirical frequencies enter the 256 backups."""
    rng = random.Random(seed)
    fitted = []
    for menu in model(task):
        actions = []
        for branches in menu:
            samples = Counter()
            for _ in range(DRAWS):
                u = rng.random()
                for probability, t, r in branches:
                    u -= probability
                    if u < 0:
                        samples[t, r] += 1
                        break
                else:
                    raise ValueError("incomplete transition law")
            require(samples.total() == DRAWS, "validation work")
            reward = sum(n * r for (_, r), n in samples.items()) / DRAWS
            weights = [(t, GAMMA * n / DRAWS) for (t, _), n in samples.items()]
            actions.append((reward, weights))
        fitted.append(actions)
    values = [0.0] * len(fitted)
    for _ in range(256):
        q = []
        for actions in fitted:
            scores = []
            for reward, weights in actions:
                value = reward
                for t, weight in weights:
                    value += weight * values[t]
                scores.append(value)
            q.append(scores)
        updated = [max(row, default=0.0) for row in q]
        if updated == values:
            break
        values = updated
    return q


def huber(x):
    return 0.5 * x * x if abs(x) <= 1 else abs(x) - 0.5


class Candidate(NamedTuple):
    step: int | None
    late: float | None
    q: tuple
    validation: float
    regret: float
    agreement: float


def compare(step, late, q, target):
    groups = list(zip(q, target, strict=True))
    quality = decisions(groups)
    value = st.fmean(
        huber(p - y) for row, truth in groups for p, y in zip(row, truth, strict=True)
    )
    return Candidate(step, late, q, value, quality["regret"], quality["concordance"])


def select(points, target):
    require(points and all(p.step is not None for p in points), "need checkpoints")
    require(
        all(
            p.late is not None and math.isfinite(p.late) and p.late >= 0 for p in points
        ),
        "late loss",
    )
    averaged = tuple(
        tuple(map(st.fmean, zip(*rows, strict=True)))
        for rows in zip(*(p.q for p in points), strict=True)
    )
    return {
        "final": points[-1],
        "training": min(points, key=lambda x: (x.late, -x.step)),
        "validation": min(points, key=lambda x: (x.validation, -x.step)),
        "regret": min(points, key=lambda x: (x.regret, -x.step)),
        "agreement": max(points, key=lambda x: (x.agreement, x.step)),
        "average": compare(None, None, averaged, target),
    }
