"""Projection counts on complete legal-pair batches. No replay samples or seeds."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import expm1, log1p

from heads import Shape


@dataclass(frozen=True)
class Menu:
    inputs: int
    active: int
    actions: int
    rows: int
    live: int
    requests: F

    def work(self, hidden=127):
        # A single action column participates in each current-state derivative.
        train = self.rows * hidden * (2 * self.inputs + 3)
        one = hidden * (self.live * self.inputs + self.requests)
        return train, one

    def indexed(self, period, hidden=127):
        """An update plus one projection per copy if all target weights change."""
        one = self.active * hidden * (self.inputs + self.actions)
        common = self.rows * hidden * (self.inputs + 2) + one
        return common, F(one, period)

    def grouped(self, hidden=127):
        """Count the alternative hidden-gradient product after pooling rows."""
        return hidden * (self.active * (2 * self.inputs + self.actions) + 2 * self.rows)

    def buffers(self, steps=1024):
        # Two dense score tables and compact u16 state codes for a fixed schedule.
        return 8 * self.active * self.actions, 2 * steps * (self.rows + self.live)


def grid(kind):
    """Across all legal actions the total direction mass is one per direction."""
    if kind == "Lake":
        width, size = 4, 16
        active = {i for i, c in enumerate("SFFFFHFHFFFHHFFG") if c not in "HG"}
    elif kind == "Cliff":
        width, size = 12, 48
        active = set(range(37))
    else:
        raise ValueError("unknown grid")

    live = 0
    for cell in active:
        y, x = divmod(cell, width)
        for a, b in ((0, -1), (0, 1), (1, 0), (-1, 0)):
            j = (y + a) * width + x + b
            if not (0 <= x + b < width and 0 <= j < size):
                j = cell
            if kind == "Cliff" and 37 <= j < 47:
                j = 36
            live += j in active
    return Menu(size, len(active), 4, 4 * len(active), live, F(4 * live))


def inventory():
    def count(stock):
        return min(5, 13 - stock)

    rows = 0
    calls = F()
    for stock in range(13):
        for order in range(count(stock)):
            rows += 1
            for demand, units in enumerate((2, 5, 7, 4, 2)):
                following = max(0, stock + order - demand)
                calls += F(units, 20) * count(following)
    return Menu(13, 13, 5, rows, rows, calls)


def distinct(states, queries):
    """Expected distinct keys in a hypothetical independent uniform sample."""
    if states <= 0 or queries <= 0:
        raise ValueError("positive counts required")
    if states == 1:
        return 1.0
    return -states * expm1(queries * log1p(-1.0 / states))


def main():
    for name in ("Cliff", "Lake", "Inventory"):
        menu = inventory() if name == "Inventory" else grid(name)
        base, one = menu.work()
        print("Grouped", menu.grouped(), sep="\t")
        for period in (1, 2, 7, 28):
            common, extra = menu.indexed(period)
            print(
                "Owned",
                period,
                common,
                f"{extra / float(common + extra):.2%}",
                sep="\t",
            )
        total = base + 2 * one
        print(name, menu, sep="\t")
        print(
            "Double",
            float(total),
            base,
            f"{2 * one / float(total):.2%}",
            *menu.buffers(),
            sep="\t",
        )
    big = Shape(512, 256, 16, 64, 64)
    for n in (1024, 10000, 1000000):
        touches = 100 * big.live
        entries = distinct(n, touches)
        print(
            "Uniform",
            n,
            round(entries, 2),
            f"{1 - entries / touches:.2%}",
            n * big.actions,
            sep="\t",
        )


if __name__ == "__main__":
    main()
