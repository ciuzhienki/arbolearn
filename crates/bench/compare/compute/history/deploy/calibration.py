"""Choose one checkpoint per task and budget from the old development and validation histories."""

import argparse
import csv
import json
import statistics as st
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parents[1] / "stream" / "support"
sys.path.insert(0, str(SUPPORT))

import calibrate
import cohort
import evidence
from cohort import BUDGETS, TASKS, TOL, require
from records import dates, digest
from tables import table

CHECKPOINTS = [f"read{i}/1" for i in range(1, 10)]


def counts(legal, window):
    cells = iter(window["cells"])
    result = []
    for menu in legal:
        if menu:
            row = [sum(item[-1] for item in next(cells)) for _ in menu]
            require(sum(row) == window["end"], "incomplete observations")
            result.append(row)
    require(next(cells, None) is None, "extra observations")
    return result


def controls():
    with (SUPPORT / "selection.tsv").open() as data:
        earlier = {
            (r["task"], int(r["updates"])): r
            for r in csv.DictReader(data, delimiter="\t")
        }
    require(set(earlier) == set(product(TASKS, BUDGETS)), "missing fixed control")
    return earlier


def rerank(folder):
    for line in (SUPPORT / "records.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if name.startswith(("development.", "validation.")):
            require(digest(folder / name) == expected, "changed calibration data")
    seeds = cohort.seeds(SUPPORT / "seeds.tsv")
    development, validation = (
        json.loads((folder / f"{panel}.json").read_bytes())["labels"]
        for panel in cohort.CALIBRATION
    )
    _, frozen = calibrate.choose(development, validation)
    require(frozen == (SUPPORT / "selection.tsv").read_text(), "fixed controls changed")
    shortlist = {
        key: calibrate.shortlist(CHECKPOINTS, scores)
        for key, scores in development.items()
    }
    scores = {key: {k: [] for k in group} for key, group in shortlist.items()}
    for pair in cohort.read(folder, "validation", seeds):
        for task, row in zip(TASKS, pair, strict=True):
            legal = row["info"]["legal"]
            menus = [menu for menu in legal if menu]
            readouts = dict(row["reads"])
            for window in row["windows"]:
                end = window["end"]
                key = f"{task}.{end}"
                seen = counts(legal, window)
                for label, values in scores[key].items():
                    step = dates(end)[int(label[4]) - 1]
                    q = evidence.audit.decode(readouts[step], menus)
                    policy = evidence.actions(q, menus, seen, 1)
                    values.append(evidence.audit.returns(task, policy)[0])
    rows = []
    for task, end in product(TASKS, BUDGETS):
        key = f"{task}.{end}"
        validated = {k: st.fmean(v) for k, v in scores[key].items()}
        for label, value in validated.items():
            if label in validation[key]:
                require(abs(value - validation[key][label]) <= TOL, "score drift")
        winner = calibrate.shortlist(shortlist[key], validated, 1)[0]
        for label in shortlist[key]:
            rows.append(
                (
                    task,
                    end,
                    label,
                    dates(end)[int(label[4]) - 1],
                    development[key][label],
                    validated[label],
                    int(label == winner),
                )
            )
    return table("task horizon read step development validation chosen", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("support_records", type=Path)
    print(rerank(parser.parse_args().support_records), end="")
