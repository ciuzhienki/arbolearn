"""Bound improvement from strictly better paths on fixed deterministic rollouts."""

from fractions import Fraction as F
from math import ceil
from typing import NamedTuple


class Step(NamedTuple):
    """One observed deterministic edge. State identity includes the model instance."""

    state: object
    action: int
    reward: int
    child: object


def best(scores):
    return max(range(len(scores)), key=scores.__getitem__)


class Scores(NamedTuple):
    mean: tuple
    path: tuple
    graph: tuple

    @property
    def strict(self):
        return max(self.graph) > max(self.path)

    @property
    def graph_winner(self):
        """Keep the original trajectory winner on a tie."""

        original = best(self.path)
        return original if self.graph[original] == max(self.graph) else best(self.graph)

    def certified(self, upper):
        """Use a public upper bound only when it is valid for all legal returns."""

        if max(self.graph) > upper:
            raise ValueError("observed return exceeds the claimed bound")
        baseline = best(self.mean)
        if max(self.graph) < upper or self.graph[baseline] == upper:
            return baseline
        return self.graph_winner

    def candidates(self):
        """Allow free fallback to the mean or any score between the path and graph maxima."""

        top = max(self.path)
        return {i for i, x in enumerate(self.graph) if x >= top} | {best(self.mean)}


def reduce_paths(paths):
    """Use complete equal-length paths and integer rewards. Preserve duplicate trajectories."""
    if not paths or not paths[0]:
        raise ValueError("need complete paths")
    horizon, start = len(paths[0]), paths[0][0].state
    edges = {}
    trials = {}
    for path in paths:
        if len(path) != horizon:
            raise ValueError("different horizons")
        current = start
        total = 0
        for depth, edge in enumerate(path):
            if edge.state != current or type(edge.reward) is not int:
                raise ValueError("disconnected path or noninteger reward")
            key = depth, current, edge.action
            if edges.setdefault(key, edge) != edge:
                raise ValueError("inconsistent deterministic edge")
            current = edge.child
            total += edge.reward
        trials.setdefault(path[0].action, []).append(total)

    actions = range(len(trials))
    if set(actions) != trials.keys():
        raise ValueError("root actions must be consecutive from zero")
    mean = tuple(F(sum(trials[a]), len(trials[a])) for a in actions)
    once = tuple(max(trials[a]) for a in actions)
    future = {path[-1].child: 0 for path in paths}
    for depth in range(horizon - 1, 0, -1):
        values = {}
        for path in paths:
            edge = path[depth]
            x = edge.reward + future[edge.child]
            values[edge.state] = max(values.get(edge.state, x), x)
        future = values
    root = (edges[0, start, a] for a in actions)
    return Scores(mean, once, tuple(e.reward + future[e.child] for e in root))


def calls(lanes):
    """Five actions in time, with six choices at every step. Reuse just the first edge at 16."""
    if type(lanes) is not int or lanes not in (14, 16):
        raise ValueError("unsupported schedule")
    steps = (lanes if lanes == 14 else 6) + lanes * 4
    return steps, steps + 1


def development():
    """Use only the previously reported development means for the original Flat schedule."""
    denominator = 128 * 512
    aim, lights = (round(F(x) * denominator) for x in ("0.0063476562", "0.0136108398"))
    required = ceil(F(2 * denominator, 200))
    return aim, lights, required


if __name__ == "__main__":
    aim, lights, required = development()
    print("First-action regret in ticks, Aim and Lights", aim, lights)
    print("Required gain", required, "maximum strict gain", aim)
    print("Strict-only changes to the original Flat excluded", aim < required)
