"""Reconstruct the model budgets, replay the trajectories and score frozen policies."""

import csv
import lzma
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "bench/compare"))

from training.quality.cliff import cliff_step

PANELS = (2277001, 2387001, 2477001, 2587001)
CAPS = (96, 768)
STATES = range(37)


def require(check, note):
    if not check:
        raise ValueError(note)


def transfer_losses():
    trials = {}
    for path in sorted((HERE.parent / "replication").glob("panel-*.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                if row["task"] == "cliff-transfer":
                    seed, budget = int(row["seed"]), int(row["simulations"])
                    trials[seed, budget] = tuple(
                        int(row[c])
                        for c in ("score", "environment_steps", "roots", "model_steps")
                    )
    require(len(trials) == 256, "incomplete transfer panel")
    return {
        key: value
        for key, value in trials.items()
        if trials[key[0], 32][0] < trials[key[0], 1][0]
    }


def execute(start, moves):
    score = 0
    s = start
    for a in moves:
        require(s != 47 and a in "0123", "invalid primitive trajectory")
        s, reward = cliff_step(s, int(a))
        score += reward
    return s, score


def validate_menu(menu):
    expected = {(s, a): str(3 - a) for s in STATES for a in range(4)}
    expected.update({(s, 4): "1" * (35 - s) for s in range(24, 34)})
    require(expected == menu, "transferred commands changed")


def read(reuse):
    menu = {}
    paths = {}
    decisions = {}
    archive = "reuse.csv.xz" if reuse else "decisions.csv.xz"
    with lzma.open(HERE / archive, "rt") as f:
        rows = csv.reader(f)
        require(next(rows) == ["source", "16", "194", "3036"], "source work")
        for kind, *args in rows:
            if kind == "menu":
                start, command, seq, reward = args
                key = int(start), int(command)
                require(
                    key not in menu and execute(key[0], seq)[1] == int(reward), "menu"
                )
                menu[key] = seq
            elif kind == "path":
                seed, visits, seq, score, roots, calls = args
                key = int(seed), int(visits)
                s, value = execute(36, seq)
                require(
                    key not in paths and (s == 47 or len(seq) == 64) and len(seq) <= 64,
                    "path",
                )
                require(value == int(score), "path score")
                paths[key] = value, len(seq), int(roots), int(calls)
            else:
                require(kind == "root", "unknown row")
                (
                    seed,
                    s,
                    library,
                    cap,
                    probes,
                    full,
                    short,
                    safe,
                    n,
                    tail,
                    m,
                    rest,
                    *extra,
                ) = map(int, args)
                key = seed, library, cap, s
                require(key not in decisions, "duplicate root")
                size = 4 + int(library == 1 and (s, 4) in menu)
                require(
                    probes == size and all(0 <= a < size for a in (full, short, safe)),
                    "illegal command",
                )
                require(
                    0 < m <= n and 0 <= tail < 24 and 0 <= rest < 24, "invalid visits"
                )
                require(
                    n <= cap - tail <= 24 * n and m <= cap - probes - rest <= 24 * m,
                    "budget",
                )
                require(
                    (n != m or (full == short and tail == probes + rest)),
                    "inconsistent prefix",
                )
                veto = cliff_step(s, int(menu[s, short][0]))[1] == -100
                require(
                    veto == (short != safe)
                    and cliff_step(s, int(menu[s, safe][0]))[1] == -1,
                    "veto",
                )
                require(len(extra) == 2 * int(reuse), "unexpected observation fields")
                if reuse:
                    picked, mask = extra
                    require(
                        0 <= picked < size and 0 < mask < 1 << size,
                        "bad observed action",
                    )
                    require(
                        mask.bit_count() <= n
                        and all(mask & (1 << a) for a in (picked, full)),
                        "unseen vote",
                    )
                    change = cliff_step(s, int(menu[s, full][0]))[1] == -100
                    require(
                        change == (picked != full)
                        and cliff_step(s, int(menu[s, picked][0]))[1] == -1,
                        "bad reuse",
                    )
                decisions[key] = full, short, safe, n, tail, m, rest, *extra
    require(len(paths) == 16 and paths == transfer_losses(), "replayed histories")
    validate_menu(menu)
    require(len(decisions) == 2 * 128 * 2 * len(CAPS) * 37, "missing decisions")
    return menu, decisions


def rollout(edges, commands, start):
    s = start
    spent = falls = 0
    while s != 47 and spent < 64:
        nxt, cost, duration = edges[s, commands[s]]
        # Only the safe rightward skill can straddle the deadline.
        if duration > 64 - spent:
            require(cost == -duration and nxt == 35, "unexpected partial command")
            spent = 64
            break
        falls += int(cost == -100)
        spent += duration
        s = nxt
    return -spent - 99 * falls, int(s == 47), falls


def results():
    menu, decisions = read(False)
    again, extra = read(True)
    require(menu == again, "changed command mapping")
    decisions.update(extra)
    edges = {key: (*execute(key[0], seq), len(seq)) for key, seq in menu.items()}
    stats = defaultdict(list)
    work = defaultdict(list)
    transitions = defaultdict(list)
    for first in PANELS:
        for seed in range(first, first + 128):
            for library in (0, 1):
                for cap in CAPS:
                    cells = [decisions[seed, library, cap, s] for s in STATES]
                    group = first, cap, library
                    work[group].extend(cells)
                    choices = {0: "full", 1: "short", 2: "safe"}
                    if first in PANELS[2:]:
                        choices[7] = "reuse"
                    outcomes = {}
                    for i, name in choices.items():
                        actions = [row[i] for row in cells]
                        values = [rollout(edges, actions, s) for s in STATES]
                        points, goals, falls = map(sum, zip(*values, strict=True))
                        stats[*group, name].append((points, goals, falls, *values[36]))
                        outcomes[name] = values
                    for old, new in (("short", "safe"), ("full", "reuse")):
                        if new not in outcomes:
                            continue
                        for before, after in zip(
                            outcomes[old], outcomes[new], strict=True
                        ):
                            require(after[2] == 0, "guarded route fell")
                            gain = after[0] - before[0]
                            if before[2]:
                                require(
                                    gain >= 36, "fall penalty did not dominate horizon"
                                )
                            else:
                                require(before == after, "safe route changed")
                            transitions[new].append((gain, after[1] - before[1]))
    return stats, work, transitions


def comparisons(reuse):
    yield "transfer", (0, "full"), (1, "full")
    yield "both", (0, "safe"), (1, "safe")
    for library, name in enumerate(("primitive", "skills")):
        if reuse:
            yield name + "_reuse", (library, "full"), (library, "reuse")
            yield name + "_vs_paid", (library, "safe"), (library, "reuse")
            continue
        yield name + "_guard", (library, "full"), (library, "safe")
        yield name + "_displaced", (library, "full"), (library, "short")
        yield name + "_veto", (library, "short"), (library, "safe")


def render():
    stats, work, transitions = results()
    lines = [
        "panel\tcap\tcomparison\tbaseline\tdelta\tse\twins\tties\tlosses\tgoals\tfall_delta\treset_delta\treset_goals"
    ]
    for first in PANELS:
        for cap in CAPS:
            for name, left, right in comparisons(first in PANELS[2:]):
                a, b = stats[first, cap, *left], stats[first, cap, *right]
                diffs = [
                    tuple(y - x for x, y in zip(one, two, strict=True))
                    for one, two in zip(a, b, strict=True)
                ]
                points, goals, falls, reset, goal, _ = zip(*diffs, strict=True)
                base = statistics.fmean(x[0] for x in a) / 37
                delta = statistics.fmean(points) / 37
                se = statistics.stdev(points) / (37 * math.sqrt(len(points)))
                ups = sum(d > 0 for d in points)
                downs = sum(d < 0 for d in points)
                lines.append(
                    f"{first}\t{cap}\t{name}\t{base:.4f}\t{delta:+.4f}\t{se:.4f}\t{ups}\t{points.count(0)}\t{downs}\t{sum(goals)}\t{sum(falls)}\t{statistics.fmean(reset):+.4f}\t{sum(goal)}"
                )
    lines.extend(
        [
            "",
            "panel\tcap\tskills\tvisits\tdiscarded\tshort_visits\tshort_discarded\tdisplaced_actions\tvetoes",
        ]
    )
    for (first, cap, library), cells in sorted(work.items()):
        means = "\t".join(
            f"{statistics.fmean(row[i] for row in cells):.4f}" for i in range(3, 7)
        )
        changes = sum(a != b for a, b, *_ in cells)
        vetoes = sum(b != c for _, b, c, *_ in cells)
        lines.append(f"{first}\t{cap}\t{library}\t{means}\t{changes}\t{vetoes}")
    lines.extend(["", "veto\tstarts\trescored\tminimum_gain\tgoals_gained\tgoals_lost"])
    for label, rows in transitions.items():
        changed = [gain for gain, _ in rows if gain]
        goals = [shift for _, shift in rows]
        lines.append(
            f"{label}\t{len(rows)}\t{len(changed)}\t{min(changed)}\t{goals.count(1)}\t{goals.count(-1)}"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
