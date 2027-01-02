"""Identify physical actions and check replay prefixes using an independent task model."""

from bisect import bisect
from collections import Counter
from functools import cache

import audit
from compute.system.replay import shuffle, words
from empirical import BITS, SINGLE
from experiment import PANELS, panel
from records import BUDGETS, TASKS, require


def encoded(number):
    return BITS.unpack(SINGLE.pack(number))[0]


@cache
def edges(task):
    model, _, _ = audit.oracle(task)
    options = []
    for origin, menu in enumerate(model):
        for order, action in enumerate(menu):
            if task == "inventory":
                # Integer cents would turn the small residual at stock 3 and order 4 into zero.
                action = list(action)
                for demand, (p, destination, reward) in enumerate(action):
                    sold = origin + order - destination
                    cost = (
                        0.55 * order
                        + 0.15 * destination
                        + 0.3 * (demand - sold)
                        + (0.2 if order else 0)
                    )
                    rounded_input = sold - cost
                    require(abs(reward - rounded_input) < 1e-12, "inventory reward")
                    action[demand] = p, destination, rounded_input
            options.append(
                tuple(
                    (s, encoded(reward), encoded(0.95) if model[s] else 0)
                    for _, s, reward in action
                )
            )
    return options


def shuffled_indices(task, seed, menus):
    model, _, _ = audit.oracle(task)
    stream = words(seed)
    indices = []
    for choices, order in zip(model, menus, strict=True):
        legal = list(range(len(choices)))
        shuffle(legal, stream)
        require(legal == order, "menu does not match replay seed")
        start = len(indices)
        indices.extend(start + action for action in legal)
        for _ in range(len(model) - 1):
            next(stream)
    return indices, stream


def observed(cell):
    return Counter({(s, r, d): n for s, r, d, n in cell})


def prefixes(options, windows):
    previous = [[Counter(), Counter()] for _ in options]
    for end, window in zip(BUDGETS, windows, strict=True):
        for allowed, old, cell in zip(options, previous, window["cells"], strict=True):
            for part, group in enumerate(cell):
                current = observed(group)
                require(
                    len(current) == len(group)
                    and current.keys() <= set(allowed)
                    and current.total() == end // 2
                    and old[part] <= current,
                    "wrong physical action or inconsistent prefix",
                )
                old[part] = current


def redraw(task, options, indices, stream, windows):
    limits = (1 / 3, 2 / 3) if task == "lake" else (0.1, 0.35, 0.7, 0.9)
    expected = [[Counter(), Counter()] for _ in options]
    step = 0
    for end, window in zip(BUDGETS, windows, strict=True):
        while step < end:
            shuffle(indices, stream)
            part = step % 2
            for i in indices:
                u = ((next(stream) >> 11) + 0.5) / 2**53
                j = bisect(limits, u)
                if (j and u - limits[j - 1] < 1e-12) or (
                    j < len(limits) and limits[j] - u < 1e-12
                ):
                    raise ValueError("draw near probability boundary")
                expected[i][part][options[i][j]] += 1
            step += 1
        for cell, counts in zip(window["cells"], expected, strict=True):
            require(list(map(observed, cell)) == counts, "seeded replay mismatch")


def validate(folder, bases, every, panels=PANELS):
    for name, n in panels.items():
        offsets = {1, 2, n // 2, n // 2 + 1, n - 1, n}
        for offset, rows in enumerate(panel(folder, name, bases), 1):
            for task, row in zip(TASKS, rows, strict=True):
                indices, stream = shuffled_indices(
                    task, row["spec"]["seed"], row["legal"]
                )
                options = edges(task)
                windows = row["windows"]
                prefixes(options, windows)
                # Cliff has a single deterministic successor in each cell.
                if task != "cliff" and (every or offset in offsets):
                    redraw(task, options, indices, stream, windows)
