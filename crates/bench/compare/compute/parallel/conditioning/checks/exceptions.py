"""Inspect the worst opened packets without changing the primary comparisons."""

import argparse
from fractions import Fraction
from itertools import chain, islice
from pathlib import Path

from inference import table
from native import reference
from order import sequence
from panels import panels
from payoff import check, menu, replay

CASES = (("a0", 9, 215, 671), ("b0", 3, 215, 330), ("b1", 0, 214, 883))


def inspect(api, records):
    from positions import Q

    keys = api.reveal()
    result = []
    for group, game, turn, index in CASES:
        roots, _ = api.read(records, group, keys[group])
        (root,) = (r for r in roots if r.game == game and len(r.moves) == turn)
        stream = replay(root, keys[group], index + 1)
        _, rows, paid, _ = next(islice(stream, index, None))
        p, q, m, w = menu(root)
        truth = sum(x * y for x, y in zip(w, q, strict=True)) / (sum(w) * Q)
        values = reference(p, api.LOW, api.HIGH, rows, paid)
        exact = {i: (m[i], Fraction(q[i], Q)) for i in paid}
        versions = []
        for start in range(4):
            word = list(chain.from_iterable(rows[start:] + rows[:start]))
            for oriented in (word, reversed(word)):
                ids = list(dict.fromkeys(oriented))
                v, chance = sequence(p, api.LOW, api.HIGH, 4, ids, exact, rational=True)
                check(chance > 0, "order probability")
                versions.append(v)
        check(
            abs(float(sum(versions) / 8) - values["rotations"]) < 1e-12, "order error"
        )
        result.append(
            {
                "group": group,
                "game": game,
                "turn": turn,
                "packet": index,
                "lengths": ",".join(str(len(r)) for r in rows),
                "paid": len(paid),
                "mass": sum(p[i] for i in paid) / sum(p),
                "min_score": min(v for _, v in paid.values()),
                "max_score": max(v for _, v in paid.values()),
                "truth": truth,
                **values,
                "min_order": float(min(versions)),
                "max_order": float(max(versions)),
            }
        )
    return table(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    with panels() as (api, _):
        print(inspect(api, args.records), end="")
