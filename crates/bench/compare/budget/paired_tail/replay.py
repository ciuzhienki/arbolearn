"""Replay the paid prefix, full sample, and true scores independently of Rust."""

import argparse
import math
import sys
from functools import cache
from pathlib import Path

from audit import LIMIT, PANELS, TASKS, H, N, read, require

sys.path.insert(
    0, str(Path(__file__).resolve().parents[5] / "docs/performance/budget/leaf-cross")
)
from leaf_audit import contract_samples, outcomes, words


def uniform(word):
    return min(((word >> 11) + 0.5) * 2**-53, math.nextafter(1.0, 0.0))


def bucket(seed):
    x = 3 * uniform(next(words(seed)))
    require(min(abs(x - 1), abs(x - 2), 3 - x) > 1e-12, "ambiguous transition")
    return int(x)


@cache
def grid(task, s, a, k):
    if task == "Cliff":
        t, fall = outcomes(s, a)[k]
        return (None if t == 47 else t), (-100 if fall else -1)
    y, x = divmod(s, 4)
    dy, dx = ((0, -1), (1, 0), (0, 1), (-1, 0))[(a + k - 1) % 4]
    t = 4 * (y + dy) + x + dx if 0 <= y + dy < 4 and 0 <= x + dx < 4 else s
    return (None if t in {5, 7, 11, 12, 15} else t), int(t == 15)


@cache
def grid_score(task, moves):
    # Slide left, forward or right with probability 1/3. Index -1 is terminal.
    edges = []
    for s, a in enumerate(moves):
        if a == "x":
            edges.append((-1, -1, -1, 0))
            continue
        outcomes = [grid(task, s, int(a), k) for k in range(3)]
        indexes = [t if t is not None else -1 for t, _ in outcomes]
        edges.append((*indexes, sum(r for _, r in outcomes)))
    values = [0.0] * (len(edges) + 1)
    for _ in range(H):
        updated = [
            (r + 0.9 * (values[i] + values[j] + values[k])) / 3 for i, j, k, r in edges
        ] + [0.0]
        if updated == values:
            break
        values = updated
    return values[36 if task == "Cliff" else 0]


@cache
def tail(amount, remaining):
    total = 0.0
    for _ in range(remaining):
        total = math.fma(0.9, total, amount)
    return total


def score(path, end=0.0):
    for reward in reversed(path):
        end = math.fma(0.9, end, reward)
    return end


def snapshot(paths, states, cliff):
    lo, hi = (-100, 0) if cliff else (0, 1)
    diffs = [[], [], []]
    for pair, live in zip(paths, states, strict=True):
        left, right = pair
        n, m = (
            H - len(p) if s is not None else 0 for p, s in zip(pair, live, strict=True)
        )
        for k, (x, y) in enumerate(((lo, hi), (0, 0), (hi, lo))):
            diffs[k].append(score(right, tail(x, m)) - score(left, tail(y, n)))
    return [math.fsum(d) / N for d in diffs]


def verify(r):
    seed = r.key
    contracts = r.task == "Contracts"
    cliff = r.task == "Cliff"
    rates = contract_samples(r.seed)[0] if contracts else None
    for moves, reported in [(r.short, r.j8), (r.long, r.j128)]:
        expected = (
            9 * (1 - 0.9 ** (H - 1)) * rates[int(moves[0])]
            if contracts
            else grid_score(r.task, moves)
        )
        require(abs(expected - reported) <= 1e-11, "wrong expected policy return")
    if not r.changes:
        return
    streams = [words(seed + i) for i in range(N)]
    states = [[36 if cliff else 0] * 2 for _ in streams]
    paths = [[[], []] for _ in streams]
    split = [False] * N
    calls = shared = two = both = 0
    checks = backed = enclosed = 0
    paid = None

    def inspect():
        nonlocal checks, backed, enclosed
        checks += 1
        backed += calls + shared
        for pair, live in zip(paths, states, strict=True):
            enclosed += sum(
                len(p) for p, s in zip(pair, live, strict=True) if s is not None
            )
        return snapshot(paths, states, cliff)

    for t in range(H):
        if all(s == [None, None] for s in states):
            break
        for i, (stream, live) in enumerate(zip(streams, states, strict=True)):
            if live == [None, None]:
                continue
            picks = [
                None if s is None else (s, int(policy[s]))
                for s, policy in zip(live, (r.short, r.long), strict=True)
            ]
            split[i] |= picks[0] != picks[1]
            saved = int(not split[i])
            cost = sum(q is not None for q in picks) - saved
            if calls == r.calls and (paid is None or r.low <= 0 < r.high):
                require(calls + cost > LIMIT, "next step was still affordable")
                if paid is None or calls < LIMIT:
                    paid = inspect()
            calls += cost
            shared += saved
            if i < 2:
                two += cost
                both += saved
            draw, pay = next(stream), uniform(next(stream))
            k = None if contracts else bucket(draw)
            for j, pick in enumerate(picks):
                if pick is None:
                    continue
                s, a = pick
                if contracts:
                    nxt, reward = (a + 1, 0) if s == 0 else (s, int(pay < rates[s - 1]))
                else:
                    nxt, reward = grid(r.task, s, a, k)
                paths[i][j].append(reward)
                live[j] = nxt if t + 1 < H else None
            if calls == r.calls:
                require(shared == r.shared, "incorrect shared cost at stop")
        if calls < r.calls and (t + 1) & t == 0:
            lower, _, upper = inspect()
            require(lower <= 1e-10 and upper >= -1e-10, "missed earlier certificate")
        if calls == r.calls and (
            calls == LIMIT or (t + 1) & t == 0 or all(s == [None, None] for s in states)
        ):
            paid = inspect()
    require(
        (checks, backed, enclosed) == (r.checks, r.backed, r.enclosed),
        "inspection work",
    )
    require((calls, shared) == (r.full_calls, r.full_shared), "full cost")
    require((two, both) == (r.two_calls, r.two_shared), "two cost")
    require(paid is not None, "partial pair step")
    lo, point, hi = paid
    # Hypothetical constant extreme tails use rounded path scores. The Rust outward intervals may be wider because each intermediate is enclosed.
    require(
        0 <= lo - r.low <= 1.0e-10 and 0 <= r.high - hi <= 1.0e-10, "wrong endpoints"
    )
    require(point == r.point, "wrong paid score")
    diffs = [score(right) - score(left) for left, right in paths]
    require(math.fsum(diffs) / N == r.full, "full score")
    require(math.fsum(diffs[:2]) / 2 == r.two, "two score")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("--sample", action="store_true")
    args = cli.parse_args()
    with args.raw.open(encoding="utf-8", newline="") as src:
        data = read(src)
    for task in TASKS:
        for panel in PANELS:
            selected = [r for r in data.values() if (r.task, r.panel) == (task, panel)]
            if args.sample:
                selected = [next(r for r in selected if r.changes)]
            for row in selected:
                try:
                    verify(row)
                except ValueError as exc:
                    raise ValueError(f"{task} {row.seed}: {exc}") from exc
            print(
                task,
                panel,
                "scored",
                len(selected),
                "replayed",
                sum(bool(r.changes) for r in selected),
            )
