"""CliffWalking dynamics and finite rollouts for the offline quality checks."""

from typing import NamedTuple


class CliffPath(NamedTuple):
    goal: bool
    score: float
    states: list[int]


def cliff_step(state, action):
    y, x = divmod(state, 12)
    dy, dx = ((-1, 0), (0, 1), (1, 0), (0, -1))[action]
    dest = 12 * min(3, max(0, y + dy)) + min(11, max(0, x + dx))
    return (36, -100) if 36 < dest < 47 else (dest, -1)


def cliff_rollout(actions, start=36):
    """Independently trace one starting state, including resets on falls."""
    return cliff_cycle([actions], start)


def cliff_cycle(policies, start=36):
    """A state can have a different next move in each phase of a plan."""
    s = start
    seen = set()
    path = [s]
    total = 0.0
    for i in range(256):
        phase = i % len(policies)
        previous = s, phase
        s, reward = cliff_step(s, policies[phase][s])
        total += 0.95**i * reward
        if previous not in seen:
            seen.add(previous)
            path.append(s)
        if s == 47:
            break
    return CliffPath(s == 47, total, path)
