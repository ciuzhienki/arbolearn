"""Exact examples for delayed heads. No random data, optimizer runs, or archives."""

from dataclasses import dataclass
from fractions import Fraction as F


def backup(evaluation, order, selection=None):
    """Greedy score in legal order. Double DQN may supply a separate selector."""
    if selection is None:
        selection = evaluation
    return evaluation[max(order, key=selection.__getitem__)]


def shift(heads):
    """Simultaneously advance the head parameters, retaining the last head."""
    return (*heads[1:], heads[-1])


def first_reward(length, k, period):
    """Synchronous fitted backups on a chain. Every state is present every step."""
    if min(length, k, period) < 1:
        raise ValueError("positive counts required")
    # The first state has a terminal reward. The last is the root.
    tables = ((0,) * length,) * (k + 1)
    for step in range(1, period * length + 1):
        tables = (tables[0], *((1, *older[:-1]) for older in tables[:-1]))
        if step % period == 0:
            tables = shift(tables)
        if tables[-1][-1]:
            return step, sum(t[-1] for t in tables[1:])
    raise AssertionError("unreachable terminal signal")


def two_updates(v, shared, rate=F(3, 4)):
    """Two opposite states. Stay in the linear ReLU and quadratic Huber regions."""
    gamma = F(4, 5)
    initial = v
    gain = F(1)
    for _ in range(2):
        old = v if shared else initial
        error = gain * v + gamma * old
        if abs(v) >= 2 or abs(error) >= 1:
            raise ValueError("outside the local example")
        v, gain = v - 2 * rate * gain * error, gain - rate * v * error / 2
    return v, gain


@dataclass(frozen=True)
class Shape:
    """Dense products for one ReLU layer with biases and a dense linear readout."""

    inputs: int = 3
    hidden: int = 32
    actions: int = 3
    rows: int = 30
    live: int = 20
    states: int = 20

    @property
    def trunk(self):
        return (self.inputs + 1) * self.hidden

    @property
    def head(self):
        return (self.hidden + 1) * self.actions

    @property
    def total(self):
        return self.trunk + self.head

    def slots(self, k, packed):
        """Weights and two moments. A separate old head needs no moments."""
        return 3 * (self.trunk + k * self.head) + (3 if packed else 1) * self.head

    def current(self, k=1):
        """Current-state forward and backward. No input gradients."""
        return self.rows * self.hidden * (2 * self.inputs + 3 * k * self.actions)

    def next(self, heads=1):
        """One feature calculation per live row and all requested output columns."""
        return self.live * self.hidden * (self.inputs + heads * self.actions)

    def costs(self):
        """Logical persistent scalars, dense multiply-adds per ordinary batch."""
        one = self.current() + self.next()
        yield "Full max", 4 * self.total, one
        yield "Full Double", 4 * self.total, one + self.next()
        yield "Immediate", 3 * self.total, one
        yield "Shared Double", self.slots(1, False), self.current() + self.next(2)
        for k in (1, 2, 9):
            yield f"Shared {k}", self.slots(k, False), self.current(k) + self.next(k)
        cache = self.states * self.actions
        yield "Closed Double", 3 * self.total + cache, self.current()


if __name__ == "__main__":
    shape = Shape()
    for name, slots, products in shape.costs():
        print(name, slots, slots * 4, products, sep="\t")
    for size in (1, 2, 9):
        print("Packed slots", size, shape.slots(size, True), sep="\t")
