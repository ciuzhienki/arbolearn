"""Deterministic prices and counterbalanced calls for paired whole-map runs."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

from diagram import EPSILON, HERE, LAWS, LAYOUTS, SCALE, Stream, check, plan

PANELS = ("dev", "validation", "blind-a", "blind-b")
TUNE = PANELS[:2]
METHODS = (
    "static",
    "once",
    "blocks",
    "whole",
    "first",
    "rebuild",
    "bounded",
    "limited",
)
REPEATS = 32


def sha(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def salts(path):
    values = json.loads(path.read_text())
    commitments = json.loads((HERE / "commitments.json").read_text())
    check(set(values) == set(PANELS) and len(set(values.values())) == 4, "panel salts")
    check(
        {k: sha(s) for k, s in values.items()} == commitments, "price seed commitments"
    )
    return values


def scenarios(panel, salt):
    train = panel in TUNE
    cells = [
        (layout, law) for layout in LAYOUTS for law in (LAWS[:2] if train else LAWS)
    ]
    for i in range(64 if train else 512):
        for layout, law in sorted(
            cells, key=lambda x: sha(f"order/{salt}/{i}/{x[0]}/{x[1]}")
        ):
            tag = f"{salt}/{layout}/{law}"
            seed = int(sha(f"quotes/{tag}/{i}")[:16], 16)
            order = "0"
            if not train:
                labels = sorted(
                    range(8), key=lambda j: sha(f"clock/{tag}/{i // 8}/{j}")
                )
                order = "".join(
                    str(labels[(i + j) % 8]) for j in [0, 1, -1, 2, -2, 3, -3, 4]
                )
            yield layout, law, i, seed, order


@dataclass(frozen=True)
class Case:
    panel: str
    layout: str
    law: str
    index: int
    seed: int
    strict: int
    loose: int
    order: str

    def job(self):
        return "\t".join(str(v) for v in vars(self).values())

    def prices(self):
        stream = Stream(self.seed)

        def draw(n):
            while True:
                value, tail = divmod(stream.next() * n, 1 << 64)
                if tail >= (1 << 64) % n:
                    return value

        levels = [draw(SCALE + 1) for _ in range(8)]
        units = [0] * 256
        for k, group in plan(self.layout).gates.items():
            flip = draw(5) == 0
            x = draw(SCALE + 1)
            if self.law == "mixed" and flip:
                group ^= 1
            units[k] = (
                x
                if self.law == "independent"
                else (85 * levels[group] + 15 * x + 50) // 100
            )
        return units


def jobs(panel, values, chosen):
    for layout, law, i, seed, order in scenarios(panel, values[panel]):
        masks = (
            [0, 0]
            if panel in TUNE
            else [chosen[layout, k] for k in ("exact", "bounded")]
        )
        yield Case(panel, layout, law, i, seed, *masks, order)


def trial_masks(layout):
    return {(name, k): mask for name, k, mask in plan(layout).masks()}


def select(groups):
    from audit import estimate

    rows = []
    costs = defaultdict(int)
    winners = {}
    for layout in LAYOUTS:
        choices = trial_masks(layout)
        control = {name: list(choices) for name in ("exact", "bounded")}
        full = len(plan(layout).order)
        for phase in TUNE:
            totals = defaultdict(int)
            cases = groups[phase, layout]
            check(len(cases) == 128, "incomplete tuning set")
            for key in sorted(set(control["exact"]) | set(control["bounded"])):
                mask = choices[key]
                for fees in cases:
                    upper, _, pending = estimate(layout, fees, mask, False)
                    lower, _, _ = estimate(layout, fees, mask, True)
                    costs[phase, layout] += 1
                    for index, passed in (
                        ("exact", not pending),
                        ("bounded", upper - lower <= EPSILON),
                    ):
                        if key in control[index]:
                            totals[index, key] += key[1] if passed else full
            for name, candidates in control.items():
                options = sorted(
                    candidates, key=lambda key, n=name: (totals[n, key], key)
                )
                finalists = options[:4] if phase == "dev" else options[:1]
                for k in options:
                    rows.append(
                        [
                            layout,
                            name,
                            phase,
                            *k,
                            choices[k],
                            totals[name, k],
                            len(cases),
                            int(k in finalists),
                        ]
                    )
                control[name] = finalists
                if phase == "validation":
                    winners[layout, name] = choices[finalists[0]]
    return winners, rows, costs
