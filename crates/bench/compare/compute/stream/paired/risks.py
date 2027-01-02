"""Describe observed risk among individual changes to a fixed average."""

from itertools import product
from statistics import fmean

from cohort import TOL
from tables import table


def area(scores):
    bad = [x for x, lost in scores if lost]
    good = [x for x, lost in scores if not lost]
    if not (good and bad):
        return None
    return fmean(0.5 if x == y else int(x > y) for x, y in product(bad, good))


def ranking(groups):
    pooled = area([x for row in groups for x in row])
    within = [v for v in map(area, groups) if v is not None]
    return (
        sum(any(event for _, event in row) for row in groups),
        "na" if pooled is None else pooled,
        len(within),
        fmean(within) if within else "na",
    )


def table_for(samples):
    rows = []
    for key, groups in samples.items():
        counts = [[(p, z) for p, g, _, _, z in row] for row in groups]
        gaps = [[(-g, z) for _, g, _, _, z in row if g is not None] for row in groups]
        bins = [[], [], []]
        for row in groups:
            for _, gap, mean, _, lost in row:
                bins[0 if gap is None else 1 + (gap > TOL)].append((mean, lost))
        cells = []
        for values in bins:
            mean = fmean(x for x, _ in values) if values else "na"
            cells.extend((len(values), sum(z for _, z in values), mean))
        rows.append((*key, len(groups), *cells, *ranking(counts), *ranking(gaps)))
    return table(
        "task updates logger fits missing missing_severe missing_delta "
        "nonpositive nonpositive_severe nonpositive_delta "
        "positive positive_severe positive_delta "
        "count_events count_auc count_mixed count_within_auc "
        "gap_events gap_auc gap_mixed gap_within_auc",
        rows,
    )
