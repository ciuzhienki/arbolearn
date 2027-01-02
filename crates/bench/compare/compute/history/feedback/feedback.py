"""Gaussian moments of a two-state Bellman mode. No fitting or sampling."""

from copy import deepcopy
from math import erfc, fsum, isfinite, sqrt
from typing import NamedTuple

EARLY = range(252, 336)
LATE = range(504, 672)
SWITCH = 401
NOISE = 0.05
COUPLED = ("X", "Y", "Half", "C", "D")
ORDINARY = ("Z", "H14", "H100", "Soft")
RATES = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10)


def kernel(name, eta, d, rho):
    """Coefficients of (z, x, f, observed reward) for the new fast iterate."""
    if name in COUPLED:
        beta = d if name == "D" else 0.9
        k = {"Y": 0, "Half": d / 2, "C": min(d, beta * (1 - d) / (1 - beta))}.get(
            name, d
        )
        a = 1 - rho * (d - k)
        return 1 - eta * (1 - beta) * a, eta * (rho * k - beta * a), 0, eta
    if name == "Table":
        return 0, 0, 0, 1 / (1 - d * rho)
    if name == "Z":
        return 1 - eta * (1 - d * rho), 0, 0, eta
    if name in ORDINARY:
        return 1 - eta, 0, eta * d * rho, eta
    raise ValueError(name)


def refresh(name, t):
    if name == "Soft":
        return 2 / 15
    if name in ("H14", "H100") and t % int(name[1:]) == 0:
        return 1
    return 0


class Failure(Exception):
    """A model has left the registered numerical range."""


class Gaussian:
    """Coordinates are z, x, f and an optional average since the switch."""

    def __init__(self):
        self.mean = [0.0] * 4
        self.cov = [[0.0] * 4 for _ in range(4)]

    def blend(self, j, weight):
        """Replace coordinate j by a blend with the new z."""
        old = 1 - weight
        self.mean[j] = old * self.mean[j] + weight * self.mean[0]
        c = self.cov
        v = old**2 * c[j][j] + 2 * weight * old * c[0][j] + weight**2 * c[0][0]
        for i in range(4):
            if i != j:
                c[j][i] = c[i][j] = old * c[j][i] + weight * c[0][i]
        c[j][j] = v

    def step(self, coeff, reward, count, copy, extra=0):
        a, b, c, g = coeff
        z, x, f, _ = self.mean
        self.mean[0] = a * z + b * x + c * f + g * reward
        cov = self.cov
        row = [a * cov[0][i] + b * cov[1][i] + c * cov[2][i] for i in range(4)]
        row[0] = a * row[0] + b * row[1] + c * row[2] + (g * NOISE) ** 2
        for i, v in enumerate(row):
            cov[0][i] = cov[i][0] = v
        self.blend(1, 1 / count)
        if copy:
            self.blend(2, copy)
        if extra:
            self.blend(3, 1 / extra)
        for i, value in enumerate(self.mean):
            if not (abs(value) <= 10000 and 0 <= cov[i][i] <= 1e8):
                raise Failure(count, i)


class Metric(NamedTuple):
    mse: float
    bias2: float
    variance: float
    wrong: float
    regret: float


def score(mean, variance, d, mu, exit_reward):
    """Present value at the root. An exact tie exits."""
    gain = d * mu - exit_reward
    margin = d * mean - exit_reward
    if variance == 0:
        wrong = float((margin > 0) != (gain > 0))
    else:
        distance = margin / (d * sqrt(2 * variance))
        wrong = erfc(distance if gain > 0 else -distance) / 2
    bias2 = (mean - mu) ** 2
    return Metric(bias2 + variance, bias2, variance, wrong, abs(gain) * wrong)


def average(rows):
    return Metric(*(fsum(col) / len(rows) for col in zip(*rows, strict=True)))


def evaluate(name, rate, d, rho, diagnostics=False):
    coeff = kernel(name, rate, d, rho)
    income = 1 - d * rho
    outputs = {"x": 1, "z": 0} if name in ORDINARY else {"x": 1}
    cells = {key: [] for key in outputs}

    def window(state, times, stops, flip=False, reset=False):
        slots = {"x": 1} if reset else outputs.copy()
        if diagnostics and flip and not reset:
            slots["post"] = 3
        series = {key: [] for key in slots}
        if reset:
            state.blend(1, 1)
        for t in times:
            age = t - SWITCH
            state.step(
                coeff,
                -income if flip else income,
                age if reset else t,
                refresh(name, t),
                age if "post" in slots else 0,
            )
            if t in stops:
                for key, i in slots.items():
                    series[key].append(
                        score(
                            state.mean[i],
                            state.cov[i][i],
                            d,
                            -1 if flip else 1,
                            0 if flip else 0.58,
                        )
                    )
        for key, rows in series.items():
            cells["x" if key == "post" else key].append(average(rows))

    common = Gaussian()
    window(common, range(1, SWITCH + 1), EARLY)
    later = range(SWITCH + 1, LATE.stop)
    window(deepcopy(common), later, LATE)
    window(deepcopy(common), later, LATE, flip=True)
    if diagnostics:
        window(common, later, LATE, flip=True, reset=True)
    return cells


def select():
    """Choose each readout's own development rate on the same nine cells."""
    selections = {}
    failures = {}
    for name in COUPLED + ORDINARY:
        failures[name] = 0
        for rate in RATES:
            try:
                grid = [evaluate(name, rate, 0.95, rho) for rho in (1, 0, -1)]
            except Failure:
                failures[name] += 1
                continue
            for key in grid[0]:
                loss = average([cell for row in grid for cell in row[key]]).mse
                candidate = (loss, rate)
                if isfinite(loss) and candidate < selections.get(
                    (name, key), (float("inf"), 0)
                ):
                    selections[name, key] = candidate
        if (name, "x") not in selections:
            raise Failure(name)
    return selections, failures


def gain(candidate, baseline):
    c, b = candidate[:3], baseline[:3]
    differences = [ref.regret - row.regret for row, ref in zip(c, b, strict=True)]
    return (
        average(c).mse < average(b).mse
        and max(differences) >= 0.001
        and min(differences) >= -0.001
    )
