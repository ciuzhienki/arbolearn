"""Post hoc check of every price pair on unrestricted walks, without the suffix graph."""

import unittest

from audit import TICKS, edges
from diagram import EPSILON, LAYOUTS, SCALE, UNIT, plan


def best(layout, prices, edge):
    """Keep the best score at each state with and without using the specified edge."""
    moves = edges(layout)
    layer = {(0, False): 0}
    complete = [-UNIT, -UNIT]
    for reward, cost in TICKS:
        next_layer = {}
        for (s, seen), value in layer.items():
            for a, (u, charged) in enumerate(moves[s]):
                k = 4 * s + a
                used = seen or k == edge
                v = value - (prices[k] * cost if charged else 0)
                if u in moves:
                    next_layer[u, used] = max(next_layer.get((u, used), -2 * UNIT), v)
                else:
                    complete[used] = max(complete[used], v + reward * (u == 63))
        layer = next_layer
    for (_, used), value in layer.items():
        complete[used] = max(complete[used], value)
    return complete


class TestWitnesses(unittest.TestCase):
    def test_forced_choices_before_pruning(self):
        for layout in LAYOUTS:
            for k, (price, cheap, gap) in plan(layout).witness.items():
                with self.subTest(layout=layout, edge=k):
                    fees = [0 if j in cheap else price for j in range(256)]
                    avoid, free = best(layout, fees, k)
                    fees[k] = SCALE
                    same, dear = best(layout, fees, k)
                    self.assertEqual(avoid, same)
                    self.assertEqual(min(free - avoid, avoid - dear), gap)
                    self.assertGreater(gap, EPSILON)


if __name__ == "__main__":
    unittest.main()
