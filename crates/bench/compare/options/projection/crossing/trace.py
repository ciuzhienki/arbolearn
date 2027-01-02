"""Rebuild first-visit actors and replay paired decisions using the physical RNG streams."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from audit import read_fits, require, write
from reference import words


def crossing(gate):
    def step(state, action, rng):
        red, col = divmod(state, 9)
        fail = action == 2 and red and col + 1 == gate
        col += action == 2 and not fail
        red ^= next(rng) >> 62 == 0
        return col + 9 * red, fail or col == 8, col == 8

    return (0, 2), 9, step


def bend(state, action, rng):
    # FrozenLake with requested direction probability .9 and two perpendicular slips.
    u = (next(rng) >> 11) * 2**-53
    direction = (action - (u < 0.05) + (u >= 0.95)) % 4
    r, c = divmod(state, 12)
    state += (-int(c > 0), 12 * (r < 2), int(c < 11), -12 * (r > 0))[direction]
    return state, state in (4, 19, 35), state == 35


def fit_actor(block, task):
    menu, _, step = task
    samples = defaultdict(lambda: {a: [] for a in menu})
    steps = 0
    for seed in range(block * 100000, block * 100000 + 4096):
        episode = words(next(words(seed)))
        dynamics, policy = words(next(episode)), words(next(episode))
        seen = {}
        state = 0
        for t in range(64):
            action = menu[(next(policy) * len(menu)) >> 64]
            seen.setdefault(state, (action, t))
            state, done, win = step(state, action, dynamics)
            if done:
                break
        steps += t + 1
        for state, (a, start) in seen.items():
            samples[state][a].append(0.97 ** (t - start) if win else 0)
    actor = {}
    for state, branches in samples.items():
        if all(branches.values()):
            scores = {a: fmean(v) for a, v in branches.items()}
            actor[state] = tuple(a for a in menu if scores[a] == max(scores.values()))
    return steps, actor


def play(actor, seed, task, review, extra=None):
    menu, width, step = task
    stream = words(seed)
    policy, dynamics = words(next(stream)), words(next(stream))
    state = elapsed = checks = interruptions = last_interrupt = 0
    prefix = []
    for t in range(64):
        choices = actor.get(state, menu)
        primitive = choices[(next(policy) * len(choices)) >> 64]
        # The frozen skill may start through source key 9 and continue through 10.
        key = 12 - width + state % width
        if key == 11:
            elapsed = 0
        command = elapsed + 1
        check = elapsed > 0 and (command in (2, 4, 8, 16, 32, 64) or t + 1 == extra)
        checks += check
        if check and primitive != 2:
            interruptions += 1
            last_interrupt = t + 1
        action = primitive if check or elapsed == 0 else 2
        if t < 3:
            prefix.append((state, primitive, action))
        elapsed = command if review and action == 2 and (elapsed or key < 10) else 0
        state, done, win = step(state, action, dynamics)
        if done:
            break
    return (
        0.97**t if win else 0.0,
        t + 1,
        checks,
        interruptions,
        command,
        last_interrupt,
        prefix,
    )


def replay(actor, task, seeds, row, validation=False):
    runs = {}
    for arm in "pr":
        runs[arm] = [play(actor, seed, task, arm == "r") for seed in seeds]
        values, lengths, checks, breaks, *_ = zip(*runs[arm], strict=True)
        field = "_validation_steps" if validation else "_steps"
        require(sum(lengths) == int(row[arm + field]), "duration")
        if not validation:
            require(abs(fmean(values) - float(row[arm])) < 1e-10, "test return")
            require(values.count(0) == int(row[arm + "_failures"]), "failures")
            if arm == "r":
                require(sum(checks) == int(row["r_checks"]), "checks")
                require(sum(breaks) == int(row["r_interrupts"]), "interruptions")
    return list(zip(seeds, runs["p"], runs["r"], strict=True))


def opposite(actor, task, pairs, history, expected, examples):
    # Prior rewards are zero and the legal menu is fixed. The prefix includes the
    # raw observation, P's proposal and the actual choice on each physical step.
    start, second, third, alternative = history
    common = [(start, 2, 2), (second, 2, 2)]
    advance = [*common, (third, alternative, 2)]
    interrupt = [*common, (third, alternative, alternative)]
    counts = Counter()
    found = {}
    for seed, p, r in pairs:
        if r[-1] != advance:
            continue
        changed = play(actor, seed, task, True, extra=3)
        require(p[-1] == changed[-1] == interrupt, "first disagreement")
        pair = (r[0] > 0, changed[0] > 0)
        counts[pair] += 1
        if pair[0] != pair[1]:
            found.setdefault(pair[0], (seed, r[1], changed[1]))
    outcomes = [(True, False), (False, True), (True, True), (False, False)]
    require(tuple(counts[k] for k in outcomes) == expected, "paired outcomes")
    require((found[True], found[False]) == examples, "opposite decisions")


def check_bend(root):
    with (root.parent / "review/2109-2112.csv").open() as stream:
        rows = {
            r["arm"]: r
            for r in csv.DictReader(stream)
            if r["task"] == "slippery-bend" and r["block"] == "2110"
        }
    task = (0, 1, 2, 3), 12, bend
    steps, actor = fit_actor(2110, task)
    seeds = range(211020000, 211021024)
    fit = {}
    for arm in "pr":
        row = rows[arm]
        require(steps == int(row["train_steps"]), "bend training")
        fit[arm] = row["j"]
        for key in ("steps", "failures", "checks", "interrupts"):
            fit[f"{arm}_{key}"] = row[key]
    pairs = replay(actor, task, seeds, fit)
    opposite(
        actor,
        task,
        pairs,
        (0, 0, 1, 1),
        (18, 7, 18, 11),
        ((211020021, 14, 64), (211020135, 11, 18)),
    )


def check(root):
    fits = {k: row for k, row in read_fits(root).items() if k[1] == "fail"}
    # Replay the largest R loss and all fits in which P or the selected R failed to finish.
    worst_fit = min(fits, key=lambda k: float(fits[k]["r"]) - float(fits[k]["p"]))
    cases = []
    for key, row in fits.items():
        selected_failure = row["v"] == "r" and int(row["r_failures"])
        if key != worst_fit and not int(row["p_failures"]) and not selected_failure:
            continue
        block, _, gate = key
        task = crossing(gate)
        steps, actor = fit_actor(block, task)
        require(steps == int(row["train_steps"]), "training steps")
        if int(row["p_timeouts"]) == 1024:
            require(actor[0] == actor[9] == (0,), "wait at reset")
        first = block * 100000
        for offset, count in [(10000, 256), (20000, 1024)]:
            seeds = range(first + offset, first + offset + count)
            pairs = replay(actor, task, seeds, row, validation=count == 256)
            gains = [r[0] - p[0] for _, p, r in pairs]
            if count == 256:
                require(abs(fmean(gains) - float(row["r_gain"])) < 1e-10, "validation")
                continue
            if (block, gate) == (2313, 8):
                opposite(
                    actor,
                    task,
                    pairs,
                    (0, 10, 11, 0),
                    (25, 1, 161, 6),
                    ((231320082, 8, 11), (231320912, 15, 14)),
                )
            worst = int(row["r_worst_seed"])
            require(abs(min(gains) - float(row["r_worst_delta"])) < 1e-10, "worst")
            require(gains[worst - first - offset] == min(gains), "worst seed")
            require(sum(g > 0 for g in gains) == int(row["r_wins"]), "wins")
            require(sum(g < 0 for g in gains) == int(row["r_losses"]), "losses")
            for seed, p, r in pairs:
                if p[0] > 0 and r[0] == 0 and (row["v"] == "r" or seed == worst):
                    cases.append(
                        {
                            "block": block,
                            "gate": gate,
                            "selected": row["v"],
                            "seed": seed,
                            "p_steps": p[1],
                            "r_steps": r[1],
                            "command": r[4],
                            "interrupts": r[3],
                            "last_interrupt": r[5],
                            "delta": -p[0],
                        }
                    )
    write(root, "failures", cases)
    check_bend(root)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
