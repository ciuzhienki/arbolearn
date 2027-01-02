"""Check coverage, charge calls and recover labels without rerunning searches."""

import gzip
import json
from hashlib import sha256
from math import isfinite
from typing import NamedTuple

from gather import encode
from oracle import target, verified
from plans import CHEAP, FLAT, FRESH, INNER, PARTICLE, PYTHON, RUST, Play, aliases, mask
from plant import BUDGETS, Case, Model, cases, require, ticket
from two import Family, root_key


class Trial(NamedTuple):
    index: int
    case: Case
    budget: int
    losses: tuple
    unit: float
    best: float
    plays: dict

    def loss(self, m):
        return self.losses[self.plays[m].action]

    def floor(self):
        return min(self.losses[:4])

    def offer(self, m):
        p = self.plays[m]
        return min(self.losses[a] for a in range(4) if p.tried >> a & 1)


def inner_losses(trial, method):
    # Labels depend on the first state the inner search actually received.
    c = trial.case
    model = Model(c)
    root = model.menu(model.start(), c.key)
    for j, row in enumerate(trial.plays[method].details):
        f = Family(*row)
        r = 1 + int(j >= 4)
        key = root_key(c.key, f.arm, r - 1, method.startswith("Fresh"))
        _, state = model.advance(root.state, root.actions[f.arm], key)
        ref = target(c, state.x, state.y)
        losses = [
            ref.loss(model.sample(state, ticket(c.key, r, f.arm, 1, i)))
            for i in range(f.n)
        ]
        best = losses.index(min(losses))
        yield r, f, best


def family_check(p, mode, budget):
    rows = [Family(*x) for x in p.details]
    n = {198: 12, 774: 48}[budget]
    require(
        len(rows) == 6
        and [x.arm for x in rows[:4]] == [0, 1, 2, 3]
        and len({x.arm for x in rows[4:]}) == 2
        and sum(x.n for x in rows) == 2 * n,
        "inner allocation",
    )
    for j, f in enumerate(rows):
        require(
            all(type(x) is int for x in f[:6])
            and f.arm in range(4)
            and f.n == n // (4 if j < 4 else 2)
            and 0 < f.mid_mask < 1 << f.n
            and 0 < f.last_mask
            and not (f.last_mask & ~f.mid_mask)
            and f.mid_mask.bit_count() <= f.mid_parents <= f.n
            and f.last_mask.bit_count() <= f.last_parents <= f.n
            and all(1 - 1e-10 <= x <= f.n + 1e-10 for x in (f.mid_ess, f.last_ess))
            and all(isfinite(x) for x in f[8:11])
            and type(f.stale) is type(f.corrected_stale) is bool,
            "inner ancestry",
        )
        if mode == "Keep":
            require(f.last_mask == (1 << f.n) - 1, "unexpected family loss")


def validate(p, budget, name):
    m = name.removeprefix("Fresh")
    calls = {"Mean": 0, "One": 4}.get(m, budget)
    require(
        all(type(x) is int and x >= 0 for x in (*p[1:8], p.elapsed))
        and type(p.action) is int
        and p.elapsed > 0
        and (p.calls, p.rows) == (calls, calls + 1)
        and p.lengths >= calls
        and p.depth <= calls
        and (
            not calls
            or calls + p.depth * (p.depth - 1) // 2 <= p.lengths <= calls * p.depth
        )
        and (
            m == "Mean"
            or (0 <= p.action < 4 and 0 < p.tried < 16 and p.tried >> p.action & 1)
        )
        and (m in PARTICLE or m == "Mean" or p.tried == 15),
        "cost or coverage",
    )
    if m in CHEAP:
        require(
            not p.details
            and p.uniforms == 0
            and p.lengths == calls
            and (
                (p.action, p.tried, p.depth, p.gaussians) == (-1, 0, 0, 0)
                if m == "Mean"
                else p.depth == 1 and p.gaussians == 4
            ),
            "cheap control",
        )
    elif m in RUST:
        require(
            len(p.details) == 4
            and mask(p.details) == 15
            and all(type(x) is int and x > 0 for x in p.details)
            and sum(p.details) == budget
            and p.uniforms == 0
            and p.gaussians == 4 * (budget + 1),
            "search visits",
        )
    elif m in FLAT:
        depth = int(m[-1])
        n = budget // depth
        require(
            p.depth == depth
            and p.lengths == n * depth * (depth + 1) // 2
            and p.gaussians == 4 + budget - n
            and p.uniforms == 4 + int(m.startswith("Menu")) * (budget - n)
            and all(type(x) is int for x in p.details)
            and sorted(p.details[:4]) == [n // 4, n // 4, n // 4 + 1, n // 4 + 1]
            and len(p.details) == 5
            and 4 <= p.details[-1] <= n
            and (m.startswith("Menu") or p.details[-1] == n),
            "flat trajectories",
        )
    elif m in PARTICLE:
        n = PARTICLE[m][0]
        steps = budget // n
        nodes, roots, ess, merged = p.details
        require(
            type(nodes) is type(roots) is int
            and steps <= roots <= 4 * steps
            and roots <= nodes <= budget
            and steps - 1e-8 <= merged <= ess + 1e-8 <= budget + 2e-8
            and merged <= nodes + 1e-8
            and 1 <= p.depth <= steps
            and p.lengths == p.uniforms
            and p.gaussians == 4 * (budget + 1),
            "particle paths",
        )
    else:
        mode = INNER[m][0]
        family_check(p, mode, budget)
        n = (budget - 6) // 16
        require(
            p.depth == 9
            and p.lengths == 6 + 88 * n
            and p.gaussians == 4 + 16 * n
            and p.uniforms == (0 if mode == "Keep" else 4 * n),
            "inner trials",
        )


def decode(row, i, case):
    index, stored, menu, cheap, panels = row
    model = Model(case)
    root = model.menu(model.start(), case.key)
    require(
        index == i
        and Case(*stored) == case
        and tuple(menu) == root.actions
        and len(set(menu)) == 4
        and set(cheap) == set(CHEAP),
        "paired input",
    )
    label = verified(case, root)
    losses = tuple(label.loss(u) for u in (*menu, root.state.mean))
    for budget, data in zip(BUDGETS, panels, strict=True):
        require(
            set(data)
            == set(RUST + PYTHON + (FRESH if case.noisy else ())) - set(aliases(case)),
            "method list",
        )
        plays = {m: Play(*p) for m, p in {**data, **cheap}.items()}
        for m, original in aliases(case).items():
            plays[m] = plays[original]
        for m, p in plays.items():
            validate(p, budget, m)
        for m, p in plays.items():
            u = m.removeprefix("Fresh")
            if u in INNER:
                fixed = plays["Keep" + str(INNER[u][1])]
                require(
                    all(
                        a[9] == b[9]
                        for a, b in zip(fixed.details[:4], p.details[:4], strict=True)
                    ),
                    "unequal initial estimates",
                )
                if m != u:
                    require(plays[u].details[:4] == p.details[:4], "fresh first round")
        yield Trial(i, case, budget, losses, label.unit, label.best, plays)


def first_readouts(trial, m):
    c = trial.case
    model = Model(c)
    menu = model.menu(model.start(), c.key)
    rewards = [-(c.x * c.x + u * u / 4) / 32 for u in menu.actions]
    rows = [Family(*x) for x in trial.plays[m].details]
    totals = [0.0] * 4
    counts = [0] * 4
    for f in rows:
        counts[f.arm] += f.n
        totals[f.arm] += f.n * (rewards[f.arm] + 7 / 8 * f.value)
    q = [v / n for v, n in zip(totals, counts, strict=True)]
    require(q.index(max(q)) == trial.plays[m].action, "outer readout")
    methods = []
    for k in ("value", "early", "shifted"):
        scores = [rewards[f.arm] + 7 / 8 * getattr(f, k) for f in rows[:4]]
        if k == "value":
            order = sorted(range(4), key=lambda a: (-scores[a], a))
            require([f.arm for f in rows[4:]] == order[:2], "outer survivor set")
        methods.append(scores.index(max(scores)))
    return (
        methods,
        sum(f.stale for f in rows[:4]),
        sum(f.corrected_stale for f in rows[:4]),
    )


def read(parts, salt):
    trials = []
    decisions = sha256()
    for start, stop, file in parts:
        with gzip.open(file, "rb") as stream:
            for i in range(start, stop):
                for c in cases(salt, i):
                    for row in decode(json.loads(next(stream)), i, c):
                        decisions.update(
                            encode(
                                [
                                    i,
                                    c,
                                    row.budget,
                                    {m: p[:8] for m, p in row.plays.items()},
                                ]
                            )
                        )
                        trials.append(row)
            require(not stream.read(1), "extra record")
    return trials, decisions.hexdigest()
