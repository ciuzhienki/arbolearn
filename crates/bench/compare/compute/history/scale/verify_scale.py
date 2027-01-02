"""Check representative policies using dense covariance solves and direct residual fits."""

import math
from statistics import fmean

from scale_data import draw, require
from scale_data import independent as prior


def counts_for(row):
    # B's variance score uses no outcomes. Emptying prior labels cannot change it.
    law, seed, order = row.seeds
    batch = row.budget // 28
    counts = [batch] * 21
    for _ in range(7):
        model = prior.Model(row.family, law, seed, counts)
        scores = list(model.priority(-1, counts, batch))
        best = max(scores)
        j = max(
            (i for i, v in enumerate(scores) if best - v <= 1e-10),
            key=lambda i: draw(order, i),
        )
        counts[j] += batch
    return bytes(counts)


def law(row, x, smooth):
    data = prior.table(row.family, row.seeds[0], x)
    if not smooth:
        return data
    sign = 1 if draw(row.seeds[0], 6) >= 0.5 else -1
    shift = 0.12 * sign * max(0.0, 1 - ((x - row.center) / row.radius) ** 2) ** 2
    return [(p - shift * (k % 3 - 1), r, b) for k, (p, r, b) in enumerate(data)]


def observe(row, smooth, j, n):
    values = []
    for k, (p, r, b) in enumerate(law(row, prior.SITES[j], smooth)):
        successes = sum(draw(row.seeds[1], 378 * i + 18 * j + k) < p for i in range(n))
        values.append(
            (
                (r * (n - successes) + (r + b) * successes) / n,
                successes / n if k < 12 else 0.0,
            )
        )
    return values


class Model(prior.Model):
    def __init__(self, row, smooth):
        self.xs = prior.SITES
        self.n = row.counts
        self.observations = [observe(row, smooth, j, n) for j, n in enumerate(self.n)]
        self.base = prior.combine([n / sum(self.n) for n in self.n], self.observations)
        r, p = prior.slopes(self.base)
        self.dr, self.dp = zip(
            *[(s - r, t - p) for s, t in map(prior.slopes, self.observations)],
            strict=True,
        )
        self.widths = {}
        self.xbar = prior.dot(self.n, self.xs) / sum(self.n)
        self.lr = self.project(self.dr)[1]
        self.lp = self.project(self.dp)[1]
        self.signal = [r + 0.2 * p for r, p in zip(self.dr, self.dp, strict=True)]

    def project(self, values):
        n = sum(self.n)
        sx = prior.dot(self.n, self.xs)
        sy = prior.dot(self.n, values)
        nx = [w * x for w, x in zip(self.n, self.xs, strict=True)]
        sxx = prior.dot(nx, self.xs)
        sxy = prior.dot(nx, values)
        return (
            (sxx * sy - sx * sxy) / (n * sxx - sx * sx),
            (n * sxy - sx * sy) / (n * sxx - sx * sx),
        )

    def fits(self, width, noise):
        if (width, noise) in self.widths:
            return self.widths[width, noise]
        # Refit the nuisance line for every sign and center. Include an explicit null.
        options = [(0.0, 0.0, 0.0, 0.25)]
        options.extend(
            (x, width, sign, 0.75 / 84) for x in prior.TARGETS for sign in (-1, 1)
        )
        terms = []
        for center, radius, sign, weight in options:

            def phi(x, c=center, r=radius, s=sign):
                return s * math.exp(-0.5 * ((x - c) / r) ** 2) if r else 0.0

            values = [phi(x) for x in self.xs]
            observed = [y - 0.11 * h for y, h in zip(self.signal, values, strict=True)]
            a, b = self.project(observed)
            loss = prior.dot(
                self.n,
                [(y - a - b * x) ** 2 for y, x in zip(observed, self.xs, strict=True)],
            )
            log_weight = math.log(weight) - loss / (2 * noise**2)
            c, d = self.project(values)
            terms.append((log_weight, [phi(x) - c - d * x for x in prior.TARGETS]))
        high = max(log_w for log_w, _ in terms)
        weights = [math.exp(log_w - high) for log_w, _ in terms]
        total = sum(weights)
        output = [
            prior.dot(weights, v) / total
            for v in zip(*(values for _, values in terms), strict=True)
        ]
        self.widths[width, noise] = (high + math.log(total), output)
        return self.widths[width, noise]

    def policy_for(self, k, budget):
        if k == 0:
            return self.policy(3 if budget == 140 else 2)
        if k < 6:
            length = (0.06, 0.09, 0.12, 0.18, 0.24)[k - 1]
            return b"".join(
                prior.solve(self.adjust(self.change(self.triangular(x, length))))[1]
                for x in prior.TARGETS
            )
        if k < 8:
            return self.policy(k - 2)
        gain = (1.0, 1.4, 1.8)[k % 3]
        noise = (0.1, 0.14, 0.18)[k % 9 // 3]
        widths = (0.018, 0.035, 0.07, 0.14)
        if k == 8:
            terms = [(1.0, [0.0] * 42)]
        elif k < 45:
            terms = [self.fits(widths[(k - 9) // 9], noise)]
        else:
            terms = [self.fits(v, noise) for v in widths]
        high = max(log_w for log_w, _ in terms)
        weights = [
            1.0 if 45 <= k < 54 else math.exp(log_w - high) for log_w, _ in terms
        ]
        policies = []
        for j, x in enumerate(prior.TARGETS):
            bump = prior.dot(weights, [values[j] for _, values in terms]) / sum(weights)
            adjusted = (
                self.lr * (x - self.xbar) + gain * 0.086 * bump,
                self.lp * (x - self.xbar) + gain * 0.12 * bump,
            )
            policies.append(prior.solve(self.adjust(adjusted))[1])
        return b"".join(policies)


def starts(table, actions=None):
    values = [0.0] * 8
    for t in (2, 1, 0):
        for i in (2 * t, 2 * t + 1):
            options = []
            for action in range(3) if actions is None else (actions[i],):
                p, r, b = table[3 * i + action]
                options.append(
                    r
                    + b * p
                    + 0.95 * (values[2 * t + 2] * (1 - p) + values[2 * t + 3] * p)
                )
            values[i] = max(options)
    return values[:6]


def check(row):
    require(row.counts == counts_for(row), "different B allocation")
    for smooth in (False, True):
        tables = [law(row, x, smooth) for x in prior.TARGETS]
        optimal = [starts(t) for t in tables]
        outer = [
            j
            for j, x in enumerate(prior.TARGETS)
            if smooth or abs(row.center - x) >= row.radius
        ]
        model = Model(row, smooth)
        for pair in row.arms.values():
            arm = pair[int(smooth)]
            actions = model.policy_for(arm.candidate, row.budget)
            require(actions == arm.actions(), "different actions")
            returns = [
                starts(t, actions[6 * j : 6 * j + 6]) for j, t in enumerate(tables)
            ]
            gaps = [
                [v - w for v, w in zip(a, b, strict=True)]
                for a, b in zip(optimal, returns, strict=True)
            ]
            regret = list(map(fmean, gaps))
            states = [v for s in gaps for v in s]
            require(
                arm.outer_pos in outer
                and max(
                    abs(fmean(map(fmean, returns)) - arm.mean),
                    abs(fmean(fmean(returns[j]) for j in outer) - arm.outside),
                    abs(max(regret) - arm.peak),
                    abs(regret[arm.pos] - arm.peak),
                    abs(max(regret[j] for j in outer) - arm.outer_peak),
                    abs(regret[arm.outer_pos] - arm.outer_peak),
                    abs(max(states) - arm.state_gap),
                    abs(states[arm.state] - arm.state_gap),
                )
                < 1e-10,
                "return mismatch",
            )
