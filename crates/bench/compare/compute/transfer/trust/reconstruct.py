"""Independent simulation of the anonymous graph, practice observations, and online choices."""

import sys
from collections import Counter
from math import sqrt
from pathlib import Path
from typing import NamedTuple

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from replay import END, Draw, library, match_routes, require, score

FIXED = ("target", "quarter", "half", "three_quarters", "source")
RULES = (*FIXED, "evidence", "drop", "slots", "practice")
BONUS = (0, 0.25, 1)
WINDOW = (1, 4, 48)
MAPS = {"same": "AB", "dual": "AD", "cross": "BE", "move": "AE"}


def variants(settings, h):
    if settings is None:
        return {
            f"{name}_{k}": (name, k)
            for name in ("target", "evidence", "practice")
            for k in range(9)
        }
    target, practice, _ = settings[h]
    choices = {
        name: (name, practice if name == "practice" else target) for name in RULES
    }
    for i in range(3):
        if i != target % 3:
            choices[f"evidence_{i}"] = ("evidence", 3 * (target // 3) + i)
    return choices


def schedule(labels):
    groups = {
        label: [i for i, s in enumerate(labels) if s == label] for label in labels
    }
    order = list(groups.values())
    plans = []
    for i in range(56):
        cycle, group = divmod(i, len(order))
        options = order[group]
        plans.append(options[cycle % len(options)])
    return plans


class Given(NamedTuple):
    groups: tuple
    prior: tuple
    slots: set
    practice: tuple


class Case(NamedTuple):
    prefix: list
    given: Given
    stages: list
    goal: list
    old: int
    source_e: int


def history(seed, blind):
    rng = Draw(seed)
    source, labels = rng.graph()
    target, _ = rng.graph()
    paths = rng.demonstrations(source, 35 if seed % 2 else 90)
    full = library(source, labels, paths)[0]
    rate = 9 if blind else 5
    observed = rng.probes(source, 0)
    modal = rng.probes(target, rate)
    groups = tuple(modal.index(label) for label in modal)
    match = match_routes(observed, modal)
    order = "".join(map(str, match)) if match else "-"
    slots = {t for i, t in enumerate(match or ()) if full & (1 << i)}
    counts = Counter((groups[match[p % 8]], p >= 8) for p in paths) if match else {}
    prior = tuple(
        (1 + counts.get((i, True), 0))
        / (2 + sum(counts.get((i, b), 0) for b in (True, False)))
        for i in range(8)
    )
    practice = [
        (groups[i], END[target[i] ^ (rng(100) < rate)]) for i in schedule(modal)
    ]
    n_e = sum(source[p % 8] == 7 for p in paths)
    schedules = (
        {"steady": (78, 78, 78), "change": (85, 15, 60)}
        if blind
        else {"steady": (70, 70, 70), "change": (80, 20, 20)}
    )
    for h in (12, 48):
        draws = [(rng(2), rng(100), rng(100) < rate) for _ in range(h * 8)]
        goal = [target.index(7) ^ flip for _, _, flip in draws]
        for name in ("same", "move") if blind else ("same", "dual", "cross"):
            paid = MAPS[name]
            initial = tuple((i, end in paid) for i, end in practice)
            given = Given(groups, prior, slots, initial)
            for law, odds in schedules.items():
                stages = []
                for j, (cue, roll, flip) in enumerate(draws):
                    protected = cue ^ (roll >= odds[3 * (j % h) // h])
                    rewards = tuple(
                        -2
                        if END[p ^ flip] not in paid
                        else (-1 if i // 4 == protected else 2)
                        for i, p in enumerate(target)
                    )
                    stages.append((cue, rewards))
                prefix = [
                    seed,
                    h,
                    name,
                    law,
                    170,
                    98,
                    168,
                    full,
                    order,
                    sum(outcome for _, outcome in initial),
                ]
                yield Case(
                    list(map(str, prefix)), given, stages, goal, target.index(4), n_e
                )


def choose(given, rule, config, stages):
    window, bonus = WINDOW[config // 3], BONUS[config % 3]
    groups, prior, slots, practice = given
    attempts = [0] * 8
    hits = [0] * 8
    if rule == "practice":
        for group, hit in practice:
            attempts[group] += 1
            hits[group] += hit
    confidence = [0.5] * 8
    fixed = FIXED.index(rule) * 0.25 if rule in FIXED else 0.0
    same_group = [[i for i, g in enumerate(groups) if g == key] for key in range(8)]

    def rate(i):
        group = groups[i]
        n, s = attempts[group], hits[group]
        t = (s + 1) / (n + 2)
        u = (s + 2 * prior[group]) / (n + 2)
        if rule == "slots":
            prediction = (s + 1 + (i in slots)) / (n + 2)
        elif prior[group] == 0.5:
            prediction = t
        else:
            weight = (
                confidence[group]
                if rule == "evidence"
                else float(n == s)
                if rule == "drop"
                else fixed
            )
            prediction = (1 - weight) * t + weight * u
        return prediction + bonus / sqrt(1 + n)

    current = [rate(i) for i in range(8)]
    history = []
    for cue, rewards in stages:
        tail = history[-window:]
        p = (1 + sum(tail)) / (2 + len(tail))
        factors = [4 - 3 * p, 4 - 3 * (1 - p)]
        best = -1
        plan = -1
        for i, v in enumerate(current):
            value = v * factors[(i // 4) ^ cue]
            if value > best:
                plan, best = i, value
        yield plan
        group = groups[plan]
        delivered = rewards[plan] != -2
        if delivered:
            guarded = plan // 4 if rewards[plan] == -1 else 1 - plan // 4
            history.append(guarded == cue)
        if rule == "evidence":
            n, s = attempts[group], hits[group]
            t = (s + 1) / (n + 2)
            u = (s + 2 * prior[group]) / (n + 2)
            if not delivered:
                t, u = 1 - t, 1 - u
            weighted = confidence[group] * u
            confidence[group] = weighted / (weighted + (1 - confidence[group]) * t)
        hits[group] += delivered
        attempts[group] += 1
        for i in same_group[group]:
            current[i] = rate(i)


class Outcome(NamedTuple):
    result: tuple
    support: int
    first: int
    never: int
    repeats: int


def check(row, case, settings):
    require(case.prefix == row[:10], "source, match, or warm-up accounting")
    h = int(row[1])
    output = {}
    for (name, (method, k)), field in zip(
        variants(settings, h).items(), row[10:], strict=True
    ):
        plans = []
        first = never = repeats = 0
        for start in range(0, 8 * h, h):
            actions = list(
                choose(case.given, method, k, case.stages[start : start + h])
            )
            plans.extend(actions)
            if row[2] == "move":
                first_delivery = next(
                    (j + 1 for j, a in enumerate(actions) if case.goal[start + j] == a),
                    h + 1,
                )
                first += first_delivery
                never += first_delivery > h
                repeats += max(0, actions.count(case.old) - 1)
        require(field.rsplit(",", 1)[-1] == "".join(map(str, plans)), f"policy {name}")
        result = score(field, case.stages, h)
        output[name] = Outcome(result, case.source_e, first, never, repeats)
    return output
