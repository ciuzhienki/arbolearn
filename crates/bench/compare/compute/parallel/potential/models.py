"""Build the finite examples and adapt their predictions without changing either search."""

import sys
from math import isclose, log
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "twice"))
try:
    from twice import Model, tsmcts
finally:
    del sys.path[0]

UNIT = log(2) / 10


def require(ok, *context):
    if not ok:
        raise AssertionError(context)


def close(x, y):
    require(isclose(x, y, abs_tol=1e-10, rel_tol=0), x, y)


def shifted(model, potential):
    def predict(s):
        p, v = model.predict(s)
        return p, v - potential(s)

    def step(s, a, rng):
        r, d, child = model.step(s, a, rng)
        return r + d * potential(child) - potential(s), d, child

    return Model(predict, step)


def centered(model, start):
    """Use the stored critic as the potential. Pay once per prediction, including the root."""

    def observe(s):
        p, v = model.predict(s)
        return s, p, v

    def step(cursor, a, rng):
        s, _, v = cursor
        r, d, child = model.step(s, a, rng)
        target = observe(child)
        return r + d * target[2] - v, d, target

    return Model(lambda cursor: (cursor[1], 0.0), step), observe(start)


def example(error, *, signal=False):
    """Use action histories as states. A length of one starts the inner search."""

    def predict(s):
        if not s:
            return ((0.5, 0.5) if signal else (0.25,) * 4), 0.0
        branch = s[0] == 1 and len(s) == 1
        if signal and (len(s) in (1, 5) or (s[0] == 1 and len(s) == 2)):
            branch = True
        value = 0
        if s[:2] == (1, 0):
            if signal:
                e = error if s[2:3] == (0,) else -error
                value = {2: 2, 3: e, 4: -2 - e}.get(len(s), 0)
            else:
                value = {4: error, 5: -error}.get(len(s), 0)
        return ((0.5, 0.5) if branch else (1.0,)), value * UNIT

    def step(s, a, rng):
        r = 0
        if not s:
            r = (0.05 if signal else 0.7, 0, -1, -2)[a]
        elif signal and s[0] == 0 and len(s) in (1, 5):
            r = -a / 100
        elif s[:2] == (1, 0) and len(s) == 5 and a == 0:
            r = 6
        return r * UNIT, float(len(s) < 5), s + (a,)

    return Model(predict, step)


class Meter:
    def __init__(self, model):
        self.model = model
        self.calls = self.steps = 0

    def predict(self, s):
        self.calls += 1
        return self.model.predict(s)

    def step(self, s, a, rng):
        self.steps += 1
        return self.model.step(s, a, rng)


class Tape:
    def __init__(self, values):
        self.items = iter(values)

    def random(self):
        return next(self.items)


def replay(model, width, uniforms, method, *, select=True, signal=False):
    """Call the unmodified reference with scripted draws for each class of outcomes."""
    rng = Tape(uniforms)
    actions = 2 if signal else 4
    meter = Meter(model)
    inner, start = centered(meter, ()) if method == "centered" else (meter, ())
    result = tsmcts(
        inner,
        start,
        particles=actions * width,
        depth=5 if signal else 10,
        candidates=actions,
        rng=rng,
        gumbels=(0.0,) * actions,
        period=4 if select else 6,
        correction="normalized" if method == "normalized" else "unnormalized",
        trace=True,
    )
    require(next(rng.items, None) is None, "unused random draws")
    cost = result.cost
    steps = 32 if signal else 86 + 6 * (method == "normalized")
    require(cost.transitions == meter.steps == steps, cost, meter.steps)
    require(cost.predictions == meter.calls == steps + 1, cost, meter.calls)
    require(cost.parent_draws == select * (2 * width if signal else 16), cost)
    return result
