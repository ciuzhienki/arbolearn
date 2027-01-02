"""Validate and summarize the two CSVs from examples/budget --action-cross.

See docs/performance/budget/action-cross-protocol.md. Redirect stdout to CSV.
Each row describes one quantity across 256 paired fits, including zeroes.
The sign counts use the event tolerance on fit totals. The two signed
amounts per fit split state contributions *before* summing within a fit.
The credit terms already include the signs in the reconstruction of L − S.
The positive count for each downside gives its frequency out of n fits.

All summaries are descriptive. Standard errors and leave-one-out ranges
describe variation across fits, with no significance or selection rule.
"""

import argparse
import csv
import itertools
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

EPS = 1e-9
HORIZON, GAMMA, REWARD_LIMIT = 512, 0.9, 100
MASS = 1 / (1 - GAMMA)
BOUND = 2 * HORIZON * GAMMA**HORIZON * REWARD_LIMIT * MASS
PANELS = (9000, 9001)
FITS = 256
# Decision states, available actions, samples per stream and pilot scale.
TASKS = {
    "Lake": (set(range(16)) - {5, 7, 11, 12, 15}, 4, 704, 1.184797606342615),
    "Cliff": (range(37), 4, 2368, 1.4232627491000718),
    "Contracts": (range(1), 8, 128, 2.4874589109586456),
}
KEY = ["panel", "task", "seed"]
WORK = ["draws_a", "draws_b", "roots", "rows8", "rows128", "changed", "missing"]
MOVES = ["state", "short", "long", "n_short", "n_long"]
COUNTS = {"panel", "seed", *WORK, *MOVES}
SCORES = ["j8", "j128", "q_j", "f_j", "t_j", "model_j8", "model_f_j"]
BOUNDS = [
    "min_f",
    "min_t",
    "tail_bound",
    "policy_residual",
    "credit_error",
    "tree_error",
]
TREE = ["q_gap", "predictions", "choices", "chance"]
FIT = [*KEY, "trust", *WORK, *SCORES, *BOUNDS]
STATE = [*KEY, *MOVES, *TREE, "fit_gap", "true_gap", "visits", "contribution"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(field, text):
    if field == "task":
        require(text in TASKS, "unknown task")
        return text
    if field in COUNTS:
        require(text.isascii() and text.isdecimal(), f"invalid {field}")
        return int(text)
    if field in TREE and not text:
        return None
    value = float(text)
    require(math.isfinite(value), f"nonfinite {field}")
    return value


def records(stream, fields):
    rows = csv.reader(stream, strict=True)
    table = "fit" if fields == FIT else "state"
    require(next(rows, None) == fields, f"unexpected {table} header")
    for row in rows:
        try:
            values = {k: parse(k, v) for k, v in zip(fields, row, strict=True)}
            item = SimpleNamespace(**values)
            require(item.panel in PANELS, "unknown panel")
            require(0 <= item.seed - item.panel * 1000 < FITS, "unexpected seed")
        except ValueError as e:
            raise ValueError(f"{table} line {rows.line_num}: {e}") from e
        yield (item.panel, item.task, item.seed), item


def check_state(row, legal, width):
    require(row.state in legal, "invalid decision state")
    require(row.short != row.long and max(row.short, row.long) < width, "bad actions")
    require(row.n_long > 0 and row.n_short + row.n_long <= 128, "bad visit counts")
    require(row.visits >= 0, "negative occupancy")
    for field in TREE:
        require((getattr(row, field) is None) == (row.n_short == 0), "missing Q data")
    if row.n_short:
        gap = math.fsum([row.fit_gap, row.predictions, row.choices, row.chance])
        require(abs(row.q_gap - gap) <= EPS, "tree reconstruction")


def check_policies(fit, states):
    # Decisions use the exact sign even when the gap is below the event tolerance.
    choices = {
        "j8": [False] * len(states),
        "j128": [True] * len(states),
        "q_j": [not s.n_short or s.q_gap > 0 for s in states],
        "f_j": [s.fit_gap > 0 for s in states],
        "t_j": [s.true_gap > 0 for s in states],
    }
    scores = {}
    for k in SCORES:
        require(
            abs(getattr(fit, k)) <= REWARD_LIMIT * MASS + EPS,
            "score outside reward bound",
        )
    for name, moves in choices.items():
        score = getattr(fit, name)
        other = scores.setdefault(tuple(moves), score)
        require(abs(score - other) <= EPS, "identical policies with unequal scores")
        # A path must first diverge at a state reachable under L. This
        # implication is directional since we only have L's occupancy.
        if all(
            use_long or s.visits == 0 for use_long, s in zip(moves, states, strict=True)
        ):
            require(abs(score - fit.j128) <= EPS, "score changed at unreachable states")
    model_gain = fit.model_f_j - fit.model_j8
    true_gain = fit.t_j - fit.j8
    if not any(choices["f_j"]):
        require(abs(model_gain) <= EPS, "identical fitted policies with unequal scores")
    for low, gain in [(fit.min_f, model_gain), (fit.min_t, true_gain)]:
        require(min(low, gain) >= -BOUND - EPS, "policy improvement bound")
        require(low <= min(gain, 0) + EPS, "inconsistent minimum")
    if fit.task == "Contracts":
        # All changes must concern the only root. Its occupancy is exactly one.
        best = max(0, states[0].fit_gap) if states else 0
        require(abs(model_gain - best) <= EPS, "Contracts fitted endpoint")
        require(abs(fit.t_j - max(fit.j8, fit.j128)) <= EPS, "Contracts true endpoint")
        require(all(abs(s.visits - 1) <= EPS for s in states), "Contracts occupancy")


def measurements(fit, states):
    legal, width, samples, scale = TASKS[fit.task]
    require(abs(fit.trust - scale) <= EPS, "wrong pilot scale")
    require(fit.draws_a == fit.draws_b == samples, "wrong observation counts")
    require(fit.roots == len(legal), "wrong root count")
    for rows, budget in [(fit.rows8, 8), (fit.rows128, 128)]:
        require(fit.roots <= rows <= fit.roots * budget, "wrong recurrent row count")
    require(len(states) == fit.changed, "wrong number of changed states")
    require(len({s.state for s in states}) == len(states), "duplicate state")
    for s in states:
        check_state(s, legal, width)
    require(sum(not s.n_short for s in states) == fit.missing, "wrong missing count")
    require(math.fsum(s.visits for s in states) <= MASS + EPS, "excess occupancy")
    require(math.isclose(fit.tail_bound, BOUND, rel_tol=1e-12), "wrong tail bound")
    check_policies(fit, states)

    # Preserve cancellation within fits, including unreachable changed states.
    known = [s for s in states if s.n_short]
    terms = {
        "credit_q": [s.visits * s.q_gap for s in known],
        "credit_predictions": [-s.visits * s.predictions for s in known],
        "credit_choices": [-s.visits * s.choices for s in known],
        "credit_chance": [-s.visits * s.chance for s in known],
        "credit_model": [s.visits * (s.true_gap - s.fit_gap) for s in known],
        "credit_missing": [s.contribution for s in states if not s.n_short],
    }
    credit = [s.contribution for s in states]
    budget = fit.j128 - fit.j8
    residual = abs(budget - math.fsum(credit))
    error = math.fsum(abs(s.contribution - s.visits * s.true_gap) for s in states)
    require(0 <= fit.tree_error <= EPS, "tree error")
    require(0 <= fit.policy_residual <= EPS and residual <= EPS, "policy residual")
    require(
        0 <= fit.credit_error <= BOUND + EPS and error <= BOUND + EPS, "credit error"
    )
    reconstructed = math.fsum(v for group in terms.values() for v in group)
    require(abs(budget - reconstructed) <= BOUND + EPS, "weighted reconstruction")

    scores = [fit.j128, fit.q_j, fit.f_j, fit.t_j]
    steps = [b - a for a, b in itertools.pairwise(scores)]
    require(abs(fit.t_j - fit.j128 - math.fsum(steps)) <= EPS, "policy identity")
    metrics = {k: [getattr(fit, k)] for k in WORK + SCORES + BOUNDS}
    metrics["unreachable"] = [sum(s.visits == 0 for s in states)]
    metrics["L-S"] = [budget]
    metrics["T-L"] = [fit.t_j - fit.j128]
    for name, value in zip(("Q-L", "F-Q", "T-F"), steps, strict=True):
        metrics[name] = [value]
    for name, score in zip("LQFT", scores, strict=True):
        metrics[f"downside_{name}"] = [max(0, fit.j8 - score)]
    return metrics | {"credit": credit} | terms


def summarize(by_seed):
    """Each fit contributes one observation, even with no disagreements."""
    seeds = sorted(by_seed)
    parts = [by_seed[s] for s in seeds]
    values = [math.fsum(group) for group in parts]
    low, high = min(values), max(values)
    n = len(values)
    total = math.fsum(values)
    below = sum(v < -EPS for v in values)
    above = sum(v > EPS for v in values)
    return {
        "n": n,
        "total": total,
        "mean": total / n,
        "se": statistics.stdev(values) / math.sqrt(n),
        "median": statistics.median(values),
        "negative": below,
        "ties": n - below - above,
        "positive": above,
        "minimum": low,
        "min_seed": seeds[values.index(low)],
        "maximum": high,
        "max_seed": seeds[values.index(high)],
        "min_mean_omit_one": math.fsum([*values, -high]) / (n - 1),
        "max_mean_omit_one": math.fsum([*values, -low]) / (n - 1),
        "negative_per_fit": math.fsum(v for group in parts for v in group if v < 0) / n,
        "positive_per_fit": math.fsum(v for group in parts for v in group if v > 0) / n,
    }


def analyze(cases, states):
    changes = defaultdict(list)
    for key, state in records(states, STATE):
        changes[key].append(state)
    panels = defaultdict(dict)
    for (panel, task, seed), fit in records(cases, FIT):
        group = panels[panel, task]
        require(seed not in group, f"duplicate fit for {task} {seed}")
        try:
            group[seed] = measurements(fit, changes.pop((panel, task, seed), []))
        except ValueError as e:
            raise ValueError(f"{task} {seed}: {e}") from e
    require(not changes, "state without matching fit")
    output = []
    for panel in PANELS:
        for task in TASKS:
            fits = panels[panel, task]
            require(len(fits) == FITS, f"incomplete panel {panel} {task}")
            for name in next(iter(fits.values())):
                values = {seed: data[name] for seed, data in fits.items()}
                row = {"panel": panel, "task": task, "metric": name}
                output.append(row | summarize(values))
    return output


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("states", type=Path)
    args = cli.parse_args(argv)
    try:
        with (
            args.cases.open(encoding="utf-8", newline="") as cases,
            args.states.open(encoding="utf-8", newline="") as states,
        ):
            table = analyze(cases, states)
    except (ValueError, OSError, OverflowError, csv.Error) as exc:
        cli.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    main()
