"""Freeze two fixed finalists and one rule per signal before comparing them on validation."""

import statistics
from collections import Counter
from dataclasses import dataclass
from itertools import permutations

from design import FEATURES, widths
from measure import render
from plan import require


@dataclass(frozen=True, order=True)
class Gate:
    feature: str
    threshold: int
    low: int
    high: int

    def assign(self, features):
        if self.feature == "fixed":
            return [self.low] * len(features)
        return [
            self.low if row[self.feature] <= self.threshold else self.high
            for row in features
        ]


def candidates(task, feature, samples):
    caps = widths(task)
    if feature == "fixed":
        return [Gate("fixed", 0, k, k) for k in caps]
    counts = Counter(f[feature] for batch in samples for f in batch.features)
    n = counts.total()
    cumulative = 0
    splits = []
    for value, count in sorted(counts.items()):
        cumulative += count
        if 8 * min(cumulative, n - cumulative) >= n:
            splits.append((cumulative, value))
    if not splits:
        return [Gate(feature, 0, k, k) for k in caps]
    thresholds = {
        min((abs(3 * seen - j * n), value) for seen, value in splits)[1] for j in (1, 2)
    }
    return [
        Gate(feature, t, a, b)
        for t in sorted(thresholds)
        for a, b in permutations(caps, 2)
    ]


def evaluate(gate, samples):
    regrets = []
    rows = low = 0
    for sample in samples:
        caps = gate.assign(sample.features)
        low += caps.count(gate.low)
        for root, d in zip(sample.inputs, sample.select(caps), strict=True):
            regrets.append(root.best - root.truth[d.action])
            rows += d.recurrent
    return statistics.fmean(regrets), rows, gate, low


def shortlist(development):
    result = {}
    for (task, budget), samples in sorted(development.items()):
        results = []
        for family in ("fixed", *FEATURES):
            rules = candidates(task, family, samples)
            ranked = sorted(evaluate(gate, samples) for gate in rules)
            for item in ranked[: 2 if family == "fixed" else 1]:
                results.append((len(rules), item))
        result[task, budget] = results
    return result


def choose(finalists, validation):
    require(set(finalists) == set(validation), "validation groups")
    choices, rows = {}, []
    for key, items in sorted(finalists.items()):
        scores = {gate: evaluate(gate, validation[key]) for _, (_, _, gate, _) in items}
        fixed = min((v for g, v in scores.items() if g.feature == "fixed"))[2]
        adaptive = min((v for g, v in scores.items() if g.feature != "fixed"))[2]
        choices[key] = {
            "fixed": fixed,
            "adaptive": adaptive,
            **{g.feature: g for g in scores if g.feature != "fixed"},
        }
        for count, (regret, cost, gate, low) in items:
            value, rows_used, _, lower = scores[gate]
            rows.append(
                [
                    *key,
                    gate.feature,
                    count,
                    gate.threshold,
                    gate.low,
                    gate.high,
                    int(gate in (fixed, adaptive)),
                    int(gate.feature != "fixed" and gate.low == gate.high),
                    low,
                    regret,
                    cost,
                    lower,
                    value,
                    rows_used,
                ]
            )
    return choices, render(
        "task B feature candidates threshold low high chosen degenerate dev_low dev_regret dev_recurrent validation_low validation_regret validation_recurrent",
        rows,
    )
