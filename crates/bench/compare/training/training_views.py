"""Reconstruct how the trainer assigned rotations and reflections to slots."""

from collections import defaultdict

import numpy as np

AUGMENTATIONS = ("d4", "d4-cycle", "d4-balanced", "d4-alternate")


def orientations(mode, rows):
    """Use flat row-major indices to align with the expanded board arrays."""
    if mode not in AUGMENTATIONS:
        raise ValueError("unknown training augmentation")
    step, slot = np.indices(rows.shape)
    preferred = ((step + slot) % 8).ravel()
    if mode == "d4":
        return preferred
    if mode == "d4-alternate":
        codes = np.zeros_like(preferred)
        seen = defaultdict(int)
        first = {}
        for i, raw in enumerate(rows.ravel()):
            key = int(raw)
            start = first.setdefault(key, sum(divmod(i, rows.shape[1])))
            if seen[key] % 2:
                codes[i] = 1 + (start + 3 * (seen[key] // 2)) % 7
            seen[key] += 1
        return codes
    if mode == "d4-cycle":
        codes = preferred.copy()
        first = {}
        seen = defaultdict(int)
        for i, raw in enumerate(rows.ravel()):
            key = int(raw)
            codes[i] = (first.setdefault(key, preferred[i]) + 3 * seen[key]) % 8
            seen[key] += 1
        return codes

    if not rows.shape[1] or rows.shape[1] % 8:
        raise ValueError("expected complete groups of eight views")
    codes = np.zeros_like(preferred)
    for bit in (1, 2, 4):
        # At each resolution require opposite bits at consecutive copies
        # of a color, both by batch and by sample. Each resulting component
        # is a path or an even cycle. Take open paths before cycles.
        edges = [[] for _ in range(rows.size)]
        for groups in (step, rows):
            by_key = defaultdict(list)
            for i, key in enumerate(zip(groups.ravel(), codes, strict=True)):
                by_key[key].append(i)
            for group in by_key.values():
                for a, b in zip(group[::2], group[1::2], strict=False):
                    edges[a].append(b)
                    edges[b].append(a)
        seen = set()
        for degree in (1, 2):
            for i, neighbors in enumerate(edges):
                if i in seen or len(neighbors) != degree:
                    continue
                queue = [(i, preferred[i] & bit)]
                while queue:
                    at, high = queue.pop()
                    if at not in seen:
                        seen.add(at)
                        codes[at] |= high
                        queue.extend(
                            (j, high ^ bit) for j in edges[at] if j not in seen
                        )
    return codes
