"""Replay one resident trace against the game and the root visit schedule.

Use exact oriented boards. A record identifies a parent state, not a tree node. The child can be inferred from its action. Only its terminal flag is present in the JSON. A later parent must be a previously reached board in the same orientation.

With distinct parents the root branch of every expansion is determined. A transposition can leave several possible branches. Check the assignment of visits in each round and the use of each edge against prior parent occurrences separately. These are necessary conditions. They cannot prove a unique or globally consistent assignment of all ambiguous occurrences. Nor do the records contain the predictions needed to reproduce rankings or prove the timed path.
"""

import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3] / "python"))
from panel_check import PASS, captures, require

FULL = (1 << 64) - 1


def terminal(board):
    own, opp, _, passes = board
    return passes >= 2 or not own or not opp or (own | opp) == FULL


@lru_cache(maxsize=8192)
def successor(board, action):
    own, opp, player, passes = board
    require(not terminal(board), "expansion after game end")
    cells = [((own >> i) & 1) - ((opp >> i) & 1) for i in range(64)]
    if action == PASS:
        require(not any(captures(cells, i, 1) for i in range(64)), "illegal pass")
        return opp, own, player ^ 1, passes + 1
    flips = captures(cells, action, 1)
    require(flips, "illegal placement")
    mask = sum(1 << i for i in flips)
    return opp ^ mask, own | mask | (1 << action), player ^ 1, 0


def events(trace):
    by_visit = {}
    padded = False
    previous = -1
    for row in trace:
        if row is None:
            padded = True
            continue
        require(not padded, "expansion after padding")
        require(type(row) is list and len(row) == 6, "bad expansion record")
        visit, action, own, opp, tag, done = row
        require(
            all(type(x) is int for x in row[:5]) and type(done) is bool, "event types"
        )
        require(previous < visit < len(trace), "visit order or range")
        require(0 <= action <= PASS and 0 <= tag <= 3, "action or parent tag")
        require(0 <= own <= FULL and 0 <= opp <= FULL and not own & opp, "parent board")
        by_visit[visit] = (own, opp, tag & 1, tag >> 1), action, done
        previous = visit
    return by_visit


def rounds(visits):
    """Rebuild the survivor sets from final counts under sequential halving."""
    live = {a for a, n in enumerate(visits) if n}
    width = len(live)
    require(1 <= width <= 16, "root shortlist")
    budget = left = sum(visits)
    levels = max(1, (width - 1).bit_length())
    completed = 0
    while left:
        quota = left if width <= 2 else max(1, budget // levels // width)
        for _ in range(quota):
            live = {a for a in live if visits[a] > completed}
            require(len(live) == min(width, left), "root visit quotas")
            yield live
            completed += 1
            left -= len(live)
            if not left:
                return
        width = max(2, width // 2)


def distinct(options, message):
    """Find distinct representatives by augmenting paths, without enumerating permutations."""
    owners = {}

    def place(i, seen):
        for item in options[i]:
            if item in seen:
                continue
            seen.add(item)
            if item not in owners or place(owners[item], seen):
                owners[item] = i
                return True
        return False

    for i in range(len(options)):
        require(place(i, set()), message)


def check(board, trace, visits):
    """Return expansion and new terminal counts, excluding the root and padding."""
    require(
        type(board) is tuple and len(board) == 4 and all(type(v) is int for v in board),
        "root format",
    )
    own, opp, player, passes = board
    require(
        0 < own <= FULL
        and 0 < opp <= FULL
        and not own & opp
        and player in (0, 1)
        and passes in (0, 1)
        and not terminal(board),
        "invalid root",
    )
    require(type(trace) is list and len(trace) in (32, 128), "trace budget")
    require(
        type(visits) is list
        and len(visits) == 65
        and all(type(x) is int and x >= 0 for x in visits)
        and sum(visits) == len(trace),
        "root counts",
    )
    recorded = events(trace)
    arrivals = defaultdict(list)
    uses = defaultdict(list)
    origins = {}
    solved = set()
    visit = terminals = 0
    for live in rounds(visits):
        choices = []
        new = []
        for _ in live:
            if visit not in recorded:
                # A skipped visit can only reuse a terminal in an earlier round.
                choices.append(solved & live)
            else:
                parent, action, done = recorded[visit]
                if parent == board:
                    require(
                        visit < len(live) and action in live,
                        "unexpected root expansion",
                    )
                    branches = {action}
                else:
                    possible = {j for j in arrivals[parent] if origins[j] & live}
                    require(possible, "unreachable parent or eliminated root branch")
                    uses[parent, action].append(possible)
                    branches = live & set().union(*(origins[j] for j in possible))
                child = successor(parent, action)
                require(terminal(child) == done, "wrong child terminal flag")
                new.append((visit, child, done, branches))
                choices.append(branches)
            visit += 1
        # Every survivor is visited exactly once. No new node can serve as a parent in this round.
        distinct(choices, "inconsistent root visits or skipped leaf")
        for index, child, done, branches in new:
            if done:
                terminals += 1
                solved.update(branches)
            else:
                origins[index] = branches
                arrivals[child].append(index)
    for options in uses.values():
        if len(options) > 1:
            distinct(options, "repeated expansion of one tree edge")
    return len(recorded), terminals
