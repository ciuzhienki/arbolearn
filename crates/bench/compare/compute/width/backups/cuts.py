"""Reconstruct the first two cuts in the short Dots schedule from recorded seeds."""
# usage: python3 -BS cuts.py --records DIR

import argparse
import math
import struct
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from report import table
from review import inventory, sources
from strong import ranks, rows
from study import HERE, decode, plans, require

BOX = decode.boxes
WORD = 2**64 - 1
GOLD = 0x9E3779B97F4A7C15
METHODS = ("M16", "T16", "W16")


def single(x):
    return struct.unpack("f", struct.pack("f", x))[0]


class Board:
    def __init__(self, legal, player, scores):
        self.legal = legal
        self.player = player
        self.scores = scores
        claimed = (1 << 24) - 1 - sum(1 << e for e in legal)
        x, y = scores
        self.key = ((claimed * 16 + x) * 16 + y) * 512 + 216 + player

    def menu(self, play):
        edges = self.legal.copy()
        BOX.Stream(WORD ^ play ^ self.key).shuffle(edges)
        return edges

    def after(self, edge):
        rest = self.legal.copy()
        rest.remove(edge)
        score = self.scores.copy()
        gain = sum(edge in f and set(f).isdisjoint(rest) for f in BOX.FACES)
        score[self.player] += gain
        return Board(rest, self.player if gain else 1 - self.player, score)

    def predict(self, play, copies, player):
        total = 0
        for i in range(copies):
            actions = self.menu(play)
            BOX.Stream(play ^ self.key ^ ((i * GOLD) & WORD)).shuffle(actions)
            actor = self.player
            score = self.scores[player]
            # Whichever legal edge of a face appears last completes that box.
            when = {a: j for j, a in enumerate(actions)}
            finishes = [0] * len(actions)
            for face in BOX.FACES:
                last = max(when.get(a, -1) for a in face)
                if last >= 0:
                    finishes[last] += 1
            for boxes in finishes:
                if boxes and actor == player:
                    score += boxes
                elif not boxes:
                    actor = 1 - actor
            total += score
        return total / copies


def ranking(logs, q, squared, count, candidates):
    sigma = max(1e-8, math.sqrt(sum(squared) / (2 * len(squared))))
    scale = math.sqrt(count) / sigma
    rank = {a: logs[a] + scale * q[a] for a in candidates}
    # Start in the stored edge order. Do not rely on tiny rounded differences.
    order = sorted((a for a in logs if a in rank), key=rank.get, reverse=True)
    for a, b in pairwise(order):
        if q[a] != q[b] or logs[a] != logs[b]:
            require(
                rank[a] - rank[b] > 1e-12 * max(1, abs(rank[a]), abs(rank[b])),
                "ambiguous comparison",
            )
    return order


def cuts(board, play, copies):
    priority = ranks(board.legal)
    edges = sorted(board.menu(play), key=priority.get, reverse=True)
    weight = {a: single(1 + x if x > 0 else 1 / (1 - x)) for a, x in priority.items()}
    mass = sum(weight.values())
    logs = {a: math.log(single(weight[a] / mass)) for a in edges}
    root = board.predict(play, copies, board.player)
    children = {a: board.after(a) for a in edges}
    q = {a: b.predict(play, copies, board.player) for a, b in children.items()}
    squared = [(estimate - root) ** 2 for estimate in q.values()]
    eight = ranking(logs, q, squared, 1, edges)[:8]
    # The first reply at each child takes the highest prior. Both players have the same squared residual in this constant sum game.
    possible = defaultdict(list)
    for a in eight:
        child = children[a]
        reply = max(child.menu(play), key=ranks(child.legal).get)
        successor = child.after(reply)
        value = successor.predict(play, copies, board.player)
        possible[successor.key].append((value - q[a]) ** 2)
        q[a] = (q[a] + value) / 2

    # A shared successor contributes once. Bound its residual over both parents. Scores are affine in the multiplier, so agreement at the two extremes fixes the set throughout.
    def finalists(bound):
        residuals = squared + [bound(x) for x in possible.values()]
        return set(ranking(logs, q, residuals, 2, eight)[:4])

    four = finalists(min)
    require(four == finalists(max), "sensitive to the order of shared replies")
    return edges[0], set(eight), four, len(possible)


def inspect(groups, unit, labels, plays):
    board = Board(*BOX._start(unit.seed))
    priority = ranks(board.legal)
    top = max(priority.values())
    best = {a for a, x in labels.items() if x == max(labels.values())}
    for v, copies in enumerate((1, 4)):
        z, eight, four, unique = cuts(board, unit.play, copies)
        require(z == plays[1, v, 32, "Z"][0], "informed choice")
        for name in METHODS:
            chosen, visits, menus, moves, admitted, tried, peak, _ns = plays[
                1, v, 32, name
            ]
            require(
                chosen in four
                and visits == 32
                and peak == 4
                and admitted == tried
                and tried.bit_count() == 16,
                "short finalists",
            )
            # At most eight more evaluations. A single line after the second cut still leaves six edges.
            extra = menus - 17 - unique
            known = 16 + 16 * 15 + unique * 14
            require(
                0 <= extra <= 8
                and (known + 6 * extra) * (copies + 1)
                <= moves
                <= (known + 14 * extra) * (copies + 1),
                "short work",
            )
            if top <= 0:
                continue
            for b in (32, 128):
                a = plays[1, v, b, name][0]
                lower = priority[a] < top
                lost = labels[a] < labels[z]
                overlap = priority[plays[1, v, b, "T16"][0]] < top
                values = [lower, lower and lost, lower and overlap]
                if b == 32:
                    values.extend(
                        (
                            lower and best.isdisjoint(eight),
                            lower
                            and not best.isdisjoint(eight)
                            and best.isdisjoint(four),
                            lower and not best.isdisjoint(four),
                            lower and z in four,
                        )
                    )
                groups[v, b, name].append(values)


def summarize(folder):
    schedule = dict(plans(HERE / "reveals.json"))
    require(
        inventory(folder, schedule) == (HERE / "records.sha256").read_bytes(),
        "archive mismatch",
    )
    groups = defaultdict(list)
    for name, batch in schedule.items():
        if name.startswith(("a-", "b-")):
            for unit, (task, labels, plays) in zip(
                batch, rows(folder / f"{name}.tsv.gz", batch), strict=True
            ):
                if task == "D":
                    inspect(groups, unit, labels, plays)
    header = (
        "leaf visits method capture lower worse_than_z also_lower_t "
        "lost_at_eight lost_at_four optimum_in_four z_in_four"
    )
    data = [header.split()]
    for key, entries in sorted(groups.items()):
        totals = list(map(sum, zip(*entries, strict=True)))
        if key[1] == 32:
            require(sum(totals[3:6]) == totals[0], "cut partition")
        else:
            totals.extend(["-"] * 4)
        data.append((*key, len(entries), *totals))
    return table(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    args = cli.parse_args()
    sources()
    require(
        summarize(args.records) == (HERE / "cuts.tsv").read_bytes(),
        "cut reconstruction",
    )
    print("Verified the separate reconstruction of the short Dots schedule.")
