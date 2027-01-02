"""Regenerate every successor and score the deployed policies from recorded predictions."""

import hashlib
import math
import struct
from bisect import bisect
from collections import Counter
from dataclasses import dataclass

import design as d
import evidence as e
from cohort import BUDGETS, COUNTS, MODELS, UNIT, dates, require

ENTRY = struct.Struct("<BBBBIIB")


@dataclass
class Window:
    task: str
    end: int
    fits: tuple
    backups: int
    full_slots: int
    prefix_slots: int
    unsupported: tuple
    losses: tuple
    last: tuple


def tickets(late, step):
    return 2 * int((step - 1) % 768 >= 384) if late else 1


def sampled(task, seed, legal, late):
    e.tape.shuffled_indices(task, seed, legal)
    law = e.tape.edges(task)
    choices, outcomes, prefs = (e.words(seed + i * UNIT) for i in range(1, 4))
    cut = (1 / 3, 2 / 3) if task == "lake" else (0.1, 0.35, 0.7, 0.9)
    base = 0
    active = []
    for state, menu in enumerate(legal):
        if menu:
            active.append((state, base, len(menu), e.index(prefs, len(menu))))
            base += len(menu)
    require(base == len(law), "wrong action count")
    for step in range(1, max(BUDGETS) + 1):
        threshold = tickets(late, step)
        batch = []
        for s, start, n, preferred in active:
            action = (
                e.index(choices, n) if next(choices) >> 57 < threshold else preferred
            )
            u = ((next(outcomes) >> 11) + 0.5) / 2**53
            k = bisect(cut, u)
            if (k and u - cut[k - 1] < 1e-12) or (k < len(cut) and cut[k] - u < 1e-12):
                raise ValueError("ambiguous transition")
            batch.append((s, action, law[start + action][k]))
        yield batch


class History:
    def __init__(self, legal):
        self.full = [(1 << len(menu)) - 1 for menu in legal]
        self.seen = [0] * len(legal)
        self.cells = [[Counter() for _ in row] for row in legal]
        self.hits = [[0] * len(row) for row in legal]
        self.backups = self.all = self.prefix = 0
        self.check = hashlib.sha256()

    def add(self, batch):
        for s, a, event in batch:
            self.seen[s] |= 1 << a
            self.cells[s][a][event] += 1
            self.hits[s][a] += 1
        buf = bytearray()
        for s, a, (next_state, reward, gamma) in batch:
            permitted = self.full[next_state]
            observed = self.seen[next_state]
            if permitted:
                require(
                    0 < observed <= permitted and gamma != 0,
                    "missing supported successor",
                )
                self.backups += 1
                self.all += permitted.bit_count()
                self.prefix += observed.bit_count()
            else:
                require(observed == gamma == 0, "unexpected terminal menu")
            buf.extend(ENTRY.pack(s, a, next_state, permitted, reward, gamma, observed))
        self.check.update(buf)

    def plans(self, legal, expected):
        kernel = tuple(
            tuple(
                e.empirical.reconstruct(
                    [(*event, n) for event, n in records.items()], legal, count
                )
                if count
                else None
                for records, count in zip(row, counts, strict=True)
            )
            for row, counts in zip(self.cells, self.hits, strict=True)
        )
        result = {}
        for floor, plan in zip(COUNTS, expected, strict=True):
            values = e.plan(legal, kernel, self.hits, floor)
            require(values == plan, "different empirical plan")
            result[floor] = bytes(a for a, m in zip(values, legal, strict=True) if m)
        return result


def decode(info, arm):
    legal = [row for row in info["legal"] if row]
    forecasts = {t: e.audit.decode(bits, legal) for t, bits in arm["reads"]}
    require(list(forecasts) == list(d.READS), "missing reads")
    sets = {}
    points = {}
    for end, item in zip(BUDGETS, arm["windows"], strict=True):
        require(
            set(item) == {"end", "huber_sum", "last", "predictions"}
            and item["end"] == end,
            "readout identity",
        )
        inputs = item["predictions"]["points"]
        for t, proj in zip(dates(end), inputs, strict=True):
            require(points.setdefault(t, proj) == proj, "different common checkpoint")
        means = [e.audit.decode(r["q"], legal) for r in e.predictions(item, None)]
        values = [*means, *(forecasts[t] for t in dates(end))]
        sets[end] = dict(zip(MODELS, values, strict=True))
    return forecasts, sets


def inspect(task, row):
    info = row["info"]
    legal = info["legal"]
    _, live, truth = e.audit.oracle(task)
    for menu, values in zip(legal, truth, strict=True):
        require(
            all(type(a) is int for a in menu)
            and sorted(menu) == list(range(len(values))),
            "wrong physical actions",
        )
    params = (len(legal) + 1) * 127 + 128 * max(map(len, legal))
    require(params == info["parameters"], "wrong parameter count")
    menus = [legal[s] for s in live]
    raw, means = zip(*(decode(info, a) for a in row["arms"]), strict=True)
    history = History(legal)
    unsupported = {}
    last_total = [0.0, 0.0]
    result = []
    for step, batch in enumerate(
        sampled(task, info["spec"]["seed"], legal, row["late"]), 1
    ):
        history.add(batch)
        if step in raw[0]:
            unsupported[step] = tuple(
                sum(
                    history.hits[s][menu[q.index(max(q))]] == 0
                    for s, menu, q in zip(live, menus, values[step], strict=True)
                )
                for values in raw
            )
        if step in BUDGETS:
            index = BUDGETS.index(step)
            counts = [tuple(history.hits[s]) for s in live]
            require(all(sum(k) == step for k in counts), "missing state")
            plans = history.plans(legal, row["plans"][index])
            fits = []
            loss = []
            last = []
            for i, models in enumerate(means):
                stats = row["arms"][i]["windows"][index]
                total = stats["huber_sum"]
                current = e.empirical.value(stats["last"])
                require(
                    math.isfinite(total)
                    and total >= last_total[i]
                    and 0 <= current <= total,
                    "invalid Huber loss",
                )
                last_total[i] = total
                loss.append(total / step)
                last.append(current)
                fits.append(
                    e.Fit(
                        task,
                        step,
                        menus,
                        counts,
                        models[step],
                        plans,
                        "",
                        "",
                        set(),
                        {},
                    )
                )
            missing = tuple(
                sum(unsupported[t][j] for t in dates(step)) for j in range(2)
            )
            result.append(
                Window(
                    task,
                    step,
                    tuple(fits),
                    history.backups,
                    history.all,
                    history.prefix,
                    missing,
                    tuple(loss),
                    tuple(last),
                )
            )
    require(row["proof"] == history.check.hexdigest(), "different rows or target menus")
    return result
