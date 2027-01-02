"""Allocate from visible prefixes only. No score from exact play enters a policy."""

from typing import NamedTuple

from streams import require

BUDGETS = (32, 64)
LEVELS = ("limited", "all")
TUNE = {
    "cycle": ("one", "eighth", "half"),
    "priority": ("weak", "conflict", "progress"),
}
REASONS = ("old_loss", "new_win", "both", "draw")


class Frame(NamedTuple):
    action: int
    original: int
    lower: int
    upper: int
    q: int
    progress: float
    visits: int
    rows: int
    plies: int
    ns: int
    solved: bool

    @property
    def switch(self):
        return self.action != self.original and self.lower >= self.upper

    def pick(self, guard):
        return self.original if guard and not self.switch else self.action

    def reason(self):
        if not self.switch:
            return None
        if self.upper == -1:
            return "both" if self.lower == 1 else "old_loss"
        return "new_win" if self.lower == 1 else "draw"


def preference(state, mode, slot):
    if mode == "conflict":
        rank = int(state.action == state.original)
    elif mode == "progress":
        rank = -state.progress
    else:
        rank = 0
    return (state.switch, rank, state.q, state.visits, slot)


def allocate(tracks, b, level, mode):
    """Spend each visit before opening its outcome. Ignore later stopping points."""
    points = [t[0] for t in tracks]
    spare = len(points) * b - sum(p.visits for p in points)
    balance = min(spare, b) if level == "limited" else spare
    active = [i for i, p in enumerate(points) if not p.solved]
    cursor = 0
    quantum = {"one": 1, "eighth": b // 8, "half": b // 2, "defer": 1}.get(mode)
    if quantum is None:
        require(mode in TUNE["priority"], "priority mode")
    while balance and active:
        if quantum:
            candidates = active
            if mode == "defer":
                candidates = [i for i in active if not points[i].switch] or active
            slot = next((i for i in candidates if i >= cursor), candidates[0])
            cursor = slot + 1
        else:
            slot = min(active, key=lambda i: preference(points[i], mode, i))
        for _ in range(min(quantum or 1, balance)):
            balance -= 1
            idx = points[slot].visits - b + 1
            points[slot] = p = tracks[slot][idx]
            if p.solved or p.visits == 3 * b // 2:
                active.remove(slot)
                break
    return points


def fixed(tracks, coins, cap):
    low, num, den = cap
    answers = []
    for row, coin in zip(tracks, coins, strict=True):
        extra = low + int(coin * den < num * (1 << 64))
        p = row[0]
        for j in range(1, extra + 1):
            if p.solved:
                break
            p = row[j]
        answers.append(p)
    return answers


def interpolate(visits, target):
    for i, cost in enumerate(visits):
        if cost == target:
            return i, 0, 1
        if cost > target:
            require(i and visits[i - 1] < target, "cost curve")
            return i - 1, target - visits[i - 1], cost - visits[i - 1]
    raise ValueError("unreachable work target")
