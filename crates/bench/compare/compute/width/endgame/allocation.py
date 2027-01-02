"""Assign four long searches using evidence through the half budget."""

from dataclasses import dataclass

from records import Readout


@dataclass(frozen=True)
class Prefix:
    first: int
    middle: Readout
    legal: int
    rank: int

    def priority(self):
        scores = sorted(self.middle.values, reverse=True)
        missing = len(scores) < self.legal
        gap = scores[0] - scores[1] if len(scores) >= 2 else -1
        return not missing, self.first == self.middle.action, gap


def assignments(prefixes):
    active = [i for i, p in enumerate(prefixes) if not p.middle.solved]

    def choose(key):
        return frozenset(sorted(active, key=lambda i: key(prefixes[i]))[:4])

    return {
        "prefix": choose(Prefix.priority),
        "shuffle": choose(lambda p: p.rank),
        "legal": choose(lambda p: -p.legal),
    }


def decisions(games, b, width):
    prefixes = [
        Prefix(
            game.samples[b, 0, b // 4].action,
            game.samples[b, 0, b // 2],
            len(game.truth),
            game.rank,
        )
        for game in games
    ]
    long = assignments(prefixes)
    selected = {
        name: [
            g.samples[b, 0, 3 * b // 2 if i in indices else b // 2]
            for i, g in enumerate(games)
        ]
        for name, indices in long.items()
    }
    selected["equal"] = [g.samples[b, 0, b] for g in games]
    selected["native"] = [g.native(b, 16) for g in games]
    selected["tuned"] = [g.native(b, width) for g in games]
    return prefixes, long, selected
