"""Decode the frozen physical choices and audit them by forward propagation."""

import csv
import lzma
import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

from collect import BLOCK, HISTORIES, REPEATS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6] / "bench/compare"))

from training.quality.cliff import cliff_step

LAWS = (1.0, 0.99, 0.9, 0.7, 1 / 3)
MENUS = ("none", "manual", "identity", "learned")
RULES = ("full", "any", "uniform", "adaptive")
CAPS = (96, 768)
LIVE = range(37)


def require(ok, note):
    if not ok:
        raise ValueError(note)


@cache
def edges(p, s, action):
    return tuple(
        (*cliff_step(s, (action + turn) % 4), q)
        for turn, q in ((0, p), (1, (1 - p) / 2), (-1, (1 - p) / 2))
        if q > 0
    )


def forward(p, inner, outer, starts, horizon=64):
    """Track time since initiation and whether any previous step fell."""
    active = {(s, 0, False): 1 / len(starts) for s in starts}
    reward = goal = failure = 0.0
    for _ in range(horizon):
        new = {}
        for (s, age, failed), mass in active.items():
            using = age > 0 or outer[s] == "4"
            command = int(inner[s] if using else outer[s])
            for dest, r, prob in edges(p, s, command):
                weight = mass * prob
                reward += weight * r
                fell = r < -1
                if fell and not failed:
                    failure += weight
                if dest == 47:
                    goal += weight
                else:
                    keep = using and age < 11 and inner[dest] != "-"
                    key = dest, age + 1 if keep else 0, failed or fell
                    new[key] = new.get(key, 0.0) + weight
        active = new
    require(abs(sum(active.values()) + goal - 1) < 1e-10, "probability mass")
    return reward, goal, failure


class Choice(NamedTuple):
    commands: str
    probes: int
    scores: tuple[float, ...]


def decode(row, mask, inner, p, cap, rule, audit):
    probes, outer, *values = row
    probes = int(probes)
    if rule not in ("adaptive", "uniform"):
        require(probes == 0, "unexpected probes")
    else:
        # Only starts which offer a macro can exceed the soft limit.
        lower = 37 * (cap // 2 if rule == "uniform" else 4)
        upper = 37 * (cap // 2) + 11 * mask.bit_count()
        require(lower <= probes <= upper, "invalid audit cost")
    require(len(outer) == 37 and not set(outer) - set("01234"), "invalid policy")
    for s in LIVE:
        if outer[s] == "4":
            require(mask & (1 << s) and inner[s] != "-", "illegal initiation")
    scores = tuple(map(float, values))
    require(len(scores) == 6, "incomplete score")
    for i, starts in [(0, LIVE), (3, [36])]:
        reward, goal, failed = scores[i : i + 3]
        require(
            -6400 <= reward <= -1 and 0 <= goal <= 1 and 0 <= failed <= 1,
            "invalid score",
        )
        require(-reward + 1e-7 >= 1 + 99 * failed, "unpaid failure")
        if audit:
            expected = forward(p, inner, outer, starts)
            for a, b in zip(scores[i : i + 3], expected, strict=True):
                require(abs(a - b) <= 1e-8, "forward score mismatch")
    return Choice(outer, probes, scores)


def check_menu(mask, inner):
    require(0 <= mask < 1 << 37, "start mask")
    require(len(inner) == 37 and not set(inner) - set("-0123"), "skill policy")
    require(len(set(inner) - {"-"}) <= 1, "matcher only identifies one direction")
    require(
        all(inner[s] != "-" or not mask & (1 << s) for s in LIVE),
        "start without skill",
    )


def read_history(rows, history, repeats=REPEATS, audit_all=False):
    def take(*tags):
        prefix = ["shift", *map(str, tags)]
        row = next(rows, None)
        require(row and row[: len(prefix)] == prefix, f"expected {prefix}")
        return row[len(prefix) :]

    success, visits, episodes, wins, initial, recurrent = take("source", history)
    prior = (0.55, 4) if history % 2 else (0.9, 16)
    require((float(success), int(visits)) == prior, "source regime")
    require(int(episodes) == 8 and 0 <= int(wins) <= 8, "episode accounting")
    require(8 <= int(initial) <= 8 * 64, "source lengths")
    require(0 < int(recurrent) <= int(visits) * int(initial), "source visits")
    constant = {}
    for law in range(len(LAWS)):
        menus, choices = {}, {}
        for index, name in enumerate(MENUS):
            bits, inner = take("menu", history, law, name)
            mask = int(bits)
            check_menu(mask, inner)
            if name == "none":
                require(not mask and inner == "-" * 37, "unexpected option")
            if name == "manual":
                require(mask & ~(0xFFF << 24) == 0, "manual initiation")
            if name != "learned":
                require(
                    constant.setdefault(name, (mask, inner)) == (mask, inner),
                    "menu drift",
                )
            menus[name] = mask, inner
            for i in range(repeats):
                for cap in CAPS:
                    for kind, rule in enumerate(RULES):
                        row = take("row", i, cap, kind)
                        audit = audit_all or (
                            i == 0 and kind == (history + law + index) % 4
                        )
                        choice = decode(row, mask, inner, LAWS[law], cap, rule, audit)
                        choices[name, i, cap, rule] = choice
                        for other in MENUS[:index]:
                            if menus[other] == (mask, inner):
                                require(
                                    choice == choices[other, i, cap, rule],
                                    "identical menu diverged",
                                )
        yield law, menus, choices, (int(wins), int(initial), int(recurrent))


def panels(audit_all=False):
    for first in HISTORIES[::BLOCK]:
        with lzma.open(HERE / f"histories-{first}.csv.xz", "rt") as raw:
            rows = csv.reader(raw)
            for history in range(first, first + BLOCK):
                for result in read_history(rows, history, audit_all=audit_all):
                    yield history, *result
            require(next(rows, None) is None, "extra records")
