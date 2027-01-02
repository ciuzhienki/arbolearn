"""Score both frozen restrictions and account for each suppressed substitution."""

import argparse
import sys
from collections import defaultdict
from functools import cache
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[4])]

import policies
from tail.escape import review as escape
from tail.escape.filters.rules import require_fall, sufficient_variation

base = escape.base
PANELS = (1600, 1800)
RULES = ("fall", "variation", "escape", "guard")
EXTRA = (
    "recovered",
    "introduced",
    "mixed",
    "forgone_wins",
    "avoided_losses",
    "blocked_reset",
    "kept_stay",
    "escape_stay",
    "blocked_return_change",
    "blocked_goal_change",
    "blocked_fall_change",
)


def restricted(p, inner, guard, proposed, fall_masks):
    commands = require_fall(guard.commands, proposed.commands, fall_masks)
    if commands == guard.commands:
        return guard
    if commands == proposed.commands:
        return proposed
    # A partial substitution can alter future visits to every other state.
    scores = tuple(
        score
        for starts in (base.LIVE, (36,))
        for score in policies.forward(p, inner, commands, starts)
    )
    return escape.Decision(commands, guard.probes, scores, guard.clean_at_reset)


def trial(rows, menu, p, i, cap, errors, setup, audit):
    row = next(rows, None)
    base.require(row, "expected Guard")
    moved, guard = escape.trial(
        chain((row,), rows), menu, p, i, cap, errors, setup, audit
    )
    # Field 42 follows the four identifiers, 37 costs, and the exit mask.
    fall = restricted(p, menu[1], guard, moved, row[42])
    variation = moved if sufficient_variation(errors) else guard
    return fall, variation, moved, guard


@cache
def stay(p, command):
    base.require(command in "0123", "reset replacement must be a primitive")
    return sum(q for t, _, q in policies.edges(p, 36, int(command)) if t == 36) ** 64


def tradeoffs(p, chosen, proposed, baseline):
    mixed = forgone = avoided = blocked = 0
    sums = [0.0] * 5
    for row, candidate, guard in zip(chosen, proposed, baseline, strict=True):
        if row.commands == candidate.commands:
            continue
        mixed += row.commands != guard.commands
        original = candidate.scores[0] - guard.scores[0]
        filtered = row.scores[0] - guard.scores[0]
        forgone += original > 1e-8 >= filtered
        avoided += original < -1e-8 <= filtered
        if row.commands[36] != candidate.commands[36]:
            blocked += 1
            sums[0] += stay(p, row.commands[36])
            sums[1] += stay(p, candidate.commands[36])
            for k in range(3):
                sums[k + 2] += row.scores[k + 3] - candidate.scores[k + 3]
    return mixed, forgone, avoided, blocked, *sums


class FilterStats(base.Tails):
    def __init__(self):
        super().__init__()
        self.extra = [0] * len(EXTRA)

    def update(self, h, total, reference, batch, extra):
        # Reuse the twelve paired offsets across slices, retaining history for the standard errors.
        self.paired.add(h, (), batch.paired.same, total, reference, batch.paired.pairs)
        for k, count in enumerate(batch.reset):
            self.reset[k] += count
        for k, v in enumerate(batch.worst):
            self.worst[k] = min(self.worst[k], v)
        for k, n in enumerate(batch.severe):
            self.severe[k] += n
            self.clusters[k].update(batch.clusters[k])
        self.extra = [x + y for x, y in zip(self.extra, extra, strict=True)]

    def summary(self):
        n = self.extra[5]
        return (
            *super().summary(),
            *self.extra[:6],
            *(x / n if n else "NA" for x in self.extra[6:]),
        )


def compare(audit_all=False):
    data = base.panels(
        audit_all, directory=HERE, ids=PANELS, tag="escape", rules=RULES, reader=trial
    )
    groups = defaultdict(FilterStats)
    for panel, h, law, menus, choices in data:
        for name, (mask, _) in menus.items():
            for cap in base.CAPS:
                sums = {
                    r: base.totals(choices, mask, name, cap, r, base.TRIALS)
                    for r in RULES
                }
                rows = {
                    r: [choices[name, i, cap, r] for i in range(base.TRIALS)]
                    for r in RULES
                }
                keys = tuple(escape.scopes(panel, law, cap, name))
                for rule in RULES[:3]:
                    left = rows[rule]
                    costs = tradeoffs(
                        base.LAWS[law], left, rows["escape"], rows["guard"]
                    )
                    for peer in ("guard", "escape"):
                        if peer == rule:
                            continue
                        right = rows[peer]
                        paired = list(zip(left, right, strict=True))
                        recovered = sum(
                            b.scores[3] < -1000 <= a.scores[3] for a, b in paired
                        )
                        introduced = sum(
                            a.scores[3] < -1000 <= b.scores[3] for a, b in paired
                        )
                        extra = recovered, introduced, *costs
                        batch = base.Tails()
                        batch.add(h, sums[rule], sums[peer], left, right)
                        for key in keys:
                            groups[*key, f"{rule}/{peer}"].update(
                                h, sums[rule], sums[peer], batch, extra
                            )
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="verify every stored score by forward propagation",
    )
    base.report(compare(parser.parse_args().all), EXTRA)
