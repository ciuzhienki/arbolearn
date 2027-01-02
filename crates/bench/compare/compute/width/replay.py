# usage: replay.py --panels DIR [--benefit]
"""Rebuild decision summaries from four new panels on one CPU architecture."""

import argparse
import gzip
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import audit
from measure import Results, select
from plan import BUDGETS, HERE, PANELS, jobs, read_salts, require


def check(directory, name, text):
    def stable(table):
        if name == "matrix.tsv":
            return [line.rsplit("\t", 2)[0] for line in table.splitlines()]
        return table

    require(stable(text) == stable((directory / name).read_text()), f"changed {name}")


def width(directory):
    seeds = read_salts(HERE / "seeds.json", check_source=True)
    blind = Results()
    stages = []
    for panel in PANELS:
        if panel == "blind-a":
            choices, table = select(*stages)
            check(HERE, "selected.tsv", table)
        phase = blind if panel.startswith("blind") else Results()
        with gzip.open(directory / f"{panel}.tsv.gz", "rt", encoding="ascii") as f:
            rows = ((audit.strip_clock(line)[0], None) for line in f)
            for job in jobs(seeds, panel):
                for batch in audit.read_pool(rows, *job):
                    phase.add(panel, batch, choices if phase is blind else None)
            require(next(rows, None) is None, "extra records")
        if phase is not blind:
            stages.append(phase.matrix)
    check(HERE, "matrix.tsv", blind.table())
    check(HERE, "paired.tsv", blind.contrasts())


def benefit(directory):
    study = HERE / "benefit"
    sys.path.insert(0, str(study))
    import dispatch
    import fit
    import readings
    import run
    from benefit.review import Evidence, Totals

    seeds = run.read_seeds(study / "seeds.json", check=True)
    coefficients = fit.fit(readings.read(directory / "dev.tsv.gz", seeds, "dev"))
    check(study, "coefficients.tsv", coefficients)
    models = fit.parse(coefficients)
    outcomes, totals = Evidence(), Totals()
    # Descriptive sensitivity only. Keep the original weights and allocations and change just the skipped tie rule.
    ties = defaultdict(list)
    errors = defaultdict(list)
    for panel in run.PANELS[1:]:
        for pool in readings.read(directory / f"{panel}.tsv.gz", seeds, panel):
            for budget in BUDGETS:
                model = models[readings.domain(pool.task), budget]
                policies, gains = dispatch.assignments(pool, budget, model)
                totals.assess(panel, pool, budget, gains)
                outcomes.add(panel, pool, budget, policies)
                if panel.startswith("blind") and pool.task == "contracts":
                    anchor, _ = readings.controls()[pool.task, budget]
                    for i, root in enumerate(pool.inputs):
                        base = root.truth[pool.arms["first"][i].action]
                        for j, level in enumerate(fit.LEVELS[1:], 1):
                            visits = budget * level // 2
                            score = root.truth[pool.arms[visits, anchor][i].action]
                            error = gains[i][j] / dispatch.SCALE - (score - base)
                            errors[budget, visits].append(error**2)
                    for name in ("exact", "shift-exact", "save", "shift-save"):
                        for root, chosen, first in zip(
                            pool.inputs,
                            policies[name].decisions,
                            pool.arms["first"],
                            strict=True,
                        ):
                            action = chosen.action if chosen.visits else first.action
                            ties[budget, name].append(root.best - root.truth[action])
    check(study, "calibration.tsv", totals.calibration())
    check(study, "matrix.tsv", outcomes.matrix())
    check(study, "paired.tsv", outcomes.paired())
    for key, values in sorted(errors.items()):
        print(
            "Contract forecast RMSE with first-maximum baseline",
            *key,
            format(statistics.fmean(values) ** 0.5, ".9g"),
        )
    for key, values in sorted(ties.items()):
        print(
            "Contracts with stable ties on skipped searches",
            *key,
            format(statistics.fmean(values), ".9g"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--benefit", action="store_true")
    args = parser.parse_args()
    (benefit if args.benefit else width)(args.panels)
    print("Verified single-architecture decision summaries without historical records")
