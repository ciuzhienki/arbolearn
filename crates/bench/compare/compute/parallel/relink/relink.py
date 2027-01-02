"""Exact reference backups on a frozen, complete batch of public paths."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from statistics import mean
from typing import NamedTuple


class Record(NamedTuple):
    state: object
    action: object
    target: Q
    proposal: Q
    reward: Q
    discount: Q = Q(1)


class Path(NamedTuple):
    root: object
    rows: tuple[Record, ...]
    reward: Q = Q(0)
    discount: Q = Q(1)


def groups(batch, t):
    keys = defaultdict(list)
    masses = {}
    for i, path in enumerate(batch):
        row = path.rows[t]
        if not (0 < row.proposal <= 1 and 0 <= row.target <= 1):
            raise ValueError("invalid action probability")
        pair = row.target, row.proposal
        if masses.setdefault((row.state, row.action), pair) != pair:
            raise ValueError("inconsistent probabilities at one public decision")
        keys[row.state].append(i)
    return keys


def depth(batch):
    if not batch or not batch[0].rows:
        raise ValueError("empty batch or suffix")
    length = len(batch[0].rows)
    if any(len(path.rows) != length for path in batch):
        raise ValueError("unaligned times")
    return length


def average(batch, values):
    per_root = defaultdict(list)
    for path, value in zip(batch, values, strict=True):
        per_root[path.root].append(Q(value))
    return {root: mean(group) for root, group in per_root.items()}


def forward(batch, pool, *, normalize=False):
    """Spread the incoming mass of every root before using the current action."""
    length = depth(batch)
    if normalize and any(
        path.reward
        or path.discount != 1
        or any(row.discount != 1 for row in path.rows)
        or any(row.reward for row in path.rows[:-1])
        for path in batch
    ):
        raise ValueError("normalization requires a terminal score and unit discounts")
    result = average(batch, (path.reward for path in batch))
    counts = Counter(path.root for path in batch)
    incoming = [
        {a: Q(path.discount if a == path.root else 0, n) for a, n in counts.items()}
        for path in batch
    ]
    for t in range(length):
        for indices in groups(batch, t).values():
            if pool:
                shared = {a: mean(incoming[i][a] for i in indices) for a in counts}
            for i in indices:
                row = batch[i].rows[t]
                for a in counts:
                    prefix = shared[a] if pool else incoming[i][a]
                    weight = prefix * Q(row.target, row.proposal)
                    result[a] += weight * row.reward
                    incoming[i][a] = weight * row.discount
    if normalize:
        for a in counts:
            total = sum(v[a] for v in incoming)
            if total == 0:
                raise ValueError("zero terminal mass")
            result[a] /= total
    return result


def backward(batch, method):
    """Time-layered dynamic programming from the same transition records."""
    if method not in ("Pool", "Table", "Present"):
        raise ValueError("unknown table")
    length = depth(batch)
    later = {}
    for t in reversed(range(length)):
        current = {}
        for key, indices in groups(batch, t).items():
            entries = defaultdict(list)
            target = {}
            weighted = []
            for i in indices:
                path = batch[i]
                row = path.rows[t]
                value = Q(row.reward)
                if t + 1 < length:
                    value += row.discount * later[path.rows[t + 1].state]
                target[row.action] = row.target
                entries[row.action].append(value)
                weighted.append(value * Q(row.target, row.proposal))
            if method == "Pool":
                current[key] = mean(weighted)
            else:
                mass = sum(target.values()) if method == "Present" else 1
                if not mass:
                    raise ValueError("no observed action with target support")
                current[key] = (
                    sum(target[a] * mean(v) for a, v in entries.items()) / mass
                )
        later = current
    return average(
        batch, (p.reward + p.discount * later[p.rows[0].state] for p in batch)
    )
