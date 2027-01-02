"""Decide a first move across a cut of a deterministic minimum-cost graph."""

from dataclasses import dataclass
from typing import NamedTuple


@dataclass
class Work:
    prefix: int = 0
    steps: int = 0
    bounds: int = 0
    moves: int = 0
    penalty: int = 0
    keys: int = 0
    labels: int = 0
    tests: int = 0
    calls: int = 0
    lookups: int = 0

    @property
    def candidates(self):
        return self.prefix + self.steps + self.bounds + self.moves + self.penalty

    @property
    def charged(self):
        return self.candidates + self.keys + self.labels + self.tests


class Cut(NamedTuple):
    state: tuple
    first: tuple
    second: tuple | None
    low: int
    high: int

    def key(self, cost):
        base, owner = self.first
        return base + cost, owner


def supported(rows):
    """Rows contain lower cost, upper cost, and a bit for every tied owner."""
    best = min(upper for _, upper, _ in rows)
    winners = 0
    for _, upper, owners in rows:
        if upper == best:
            winners |= owners
    for lower, _, owners in rows:
        if lower < best:
            winners &= owners
    return winners


def _keep(slots, pair):
    # Later transitions are identical for all labels reaching this state.
    for i, current in enumerate(slots):
        if pair[1] == current[1]:
            if pair >= current:
                return
            del slots[i]
            break
    if not slots or pair < slots[0]:
        slots.insert(0, pair)
    elif len(slots) == 1 or pair < slots[1]:
        slots.insert(1, pair)
    del slots[2:]


def frontier(model, depth, ordinary):
    live = {model.start: [(0, None)]}
    work = model.work
    for _ in range(depth):
        nxt = {}
        for state, slots in live.items():
            for action, cost, child in model.edges(state):
                work.prefix += 1
                dest = nxt.setdefault(child, [])
                for base, label in slots:
                    work.labels += 1
                    pair = base + cost, action if label is None else label
                    if ordinary:
                        _keep(dest, pair)
                    elif not dest or pair < dest[0]:
                        dest[:] = [pair]
        live = nxt
    return [
        Cut(s, slots[0], slots[1] if len(slots) == 2 else None, *model.interval(s))
        for s, slots in live.items()
    ]


def decide(rows, rule, solve, work):
    """Maintain the best upper pair and search the remaining lower pairs."""
    if rule not in {"Value", "Ordinary", "Owner", "Rival", "Other", "Predict"}:
        raise ValueError("unknown proof rule")
    best = min(row.key(row.high) for row in rows)
    work.tests += len(rows)
    if rule == "Predict":
        return best[1]
    ordinary = rule in ("Ordinary", "Rival")
    queue = sorted(
        (r for r in rows if r.low < r.high),
        key=lambda r: (r.key(r.low), r.state),
    )
    work.keys += len(queue)
    remaining = (1 << len(queue)) - 1
    while remaining:
        scan = remaining
        pick = None
        threshold = best
        while scan:
            bit = scan & -scan
            scan -= bit
            row = queue[bit.bit_length() - 1]
            work.tests += 1
            key = row.key(row.low)
            if key >= best or key > threshold:
                break
            if rule != "Value" and key[1] == best[1]:
                if not ordinary or row.second is None:
                    continue
                alt, rival = row.second
                key = alt + row.low, rival
                if key >= best:
                    continue
            if rule in ("Value", "Ordinary", "Owner"):
                pick = remaining & -remaining
                break
            if (
                pick is None
                or key < threshold
                or (key == threshold and row.state < queue[pick.bit_length() - 1].state)
            ):
                pick, threshold = bit, key
            if rule == "Other":
                break
        if pick is None:
            break
        row = queue[pick.bit_length() - 1]
        remaining -= pick
        answer = solve(row.state)
        work.calls += 1
        if not row.low <= answer <= row.high:
            raise ArithmeticError("invalid suffix interval")
        best = min(best, row.key(answer))
    return best[1]


def hindsight(rows, values):
    """Fewest exact suffix queries proving the canonical action in this box."""
    actual = min(row.key(values[row.state]) for row in rows)
    owner = actual[1]
    upper = min(row.key(row.high) for row in rows if row.first[1] == owner)
    rivals = [row for row in rows if row.first[1] != owner]
    cost = int(upper > actual) + sum(row.key(row.low) < actual for row in rivals)
    if all(row.key(values[row.state]) >= upper for row in rivals):
        cost = min(cost, sum(row.key(row.low) < upper for row in rivals))
    return cost
