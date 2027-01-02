"""Compare continued imitation on three independent acquisition policies."""

from statistics import fmean

from evidence import (
    HERE,
    TEST,
    TRAIN,
    VIEWS,
    count,
    estimate,
    number,
    objects,
    panel,
    require,
    rewards,
    run,
    score,
    table,
    teacher,
    work,
)

STUDY = HERE / "collection"
ARMS = ("Uniform", "Student", "Teacher")
FIT = ("Initial", *ARMS)
HALF = TRAIN // 2


def validate(task, block):
    for name in ("initial_labels", "uniform_labels"):
        teacher(task, block[name], HALF)
    work(block["teacher_labels"], HALF)
    teacher(task, block["diagnostic_labels"], TEST)
    roots = score(task, block["teacher"]["score"])
    work(block["teacher"]["work"], roots)
    students = objects(block["students"], "view", VIEWS)
    for row in students.values():
        teacher(task, row["student_labels"], HALF)
        teacher(task, row["diagnostic_labels"], TEST)
        arms = objects(row["arms"], "arm", ARMS)
        for entry in arms.values():
            count(entry["updates"], 768, 768)
        reports = {name: a["report"] for name, a in arms.items()}
        reports["Initial"] = row["initial"]
        for report in reports.values():
            score(task, report["score"])
            for mode in ("random", "pilot"):
                readout = report[mode]
                count(readout["correct"], 0, TEST)
                require(number(readout["ce"]) >= 0 and readout["mse"] is None, mode)
        row["arms"] = reports
    block["students"] = students


def read(raw=None):
    return panel(STUDY, 37_000_000, validate, raw)


def arms(blocks, view):
    return [row["students"][view]["arms"] for row in blocks]


def contrast(row, candidate, control="Uniform"):
    return [
        x - y
        for x, y in zip(rewards(row[candidate]), rewards(row[control]), strict=True)
    ]


def returns(task, view, group):
    means = [fmean(fmean(rewards(r[arm])) for r in group) for arm in FIT]
    pairs = [contrast(r, "Student") for r in group]
    diff = [fmean(d) for d in pairs]
    starts = [x for row in pairs for x in row]
    return [
        f"{task} {view}",
        *(f"{m:.2f}" for m in means),
        estimate(diff),
        estimate([fmean(contrast(r, "Teacher")) for r in group]),
        estimate([fmean(contrast(r, "Student", "Teacher")) for r in group]),
        f"{sum(x > 0 for x in diff)}/{sum(x < 0 for x in diff)}",
        f"{sum(x > 0 for x in starts)}/{sum(x < 0 for x in starts)}",
        f"{min(starts):.2f}",
    ]


def diagnostics(task, view, group):
    def classify(name, source):
        accuracy = fmean(r[name][source]["correct"] / TEST for r in group)
        loss = fmean(r[name][source]["ce"] for r in group)
        return f"{100 * accuracy:.2f} / {loss:.3f}"

    return [
        f"{task} {view}",
        *(classify(a, src) for src in ("random", "pilot") for a in FIT),
    ]


def effort(task, view, blocks):
    rows = [r["students"][view] for r in blocks]
    shared = sum(b["initial_labels"]["counts"]["transitions"] for b in blocks)
    extra = [
        sum(b["uniform_labels"]["counts"]["transitions"] for b in blocks),
        sum(r["student_labels"]["counts"]["transitions"] for r in rows),
        sum(b["teacher_labels"]["transitions"] for b in blocks),
    ]
    return [
        f"{task} {view}",
        *(n + shared for n in extra),
        sum(b["diagnostic_labels"]["counts"]["transitions"] for b in blocks),
        sum(r["diagnostic_labels"]["counts"]["transitions"] for r in rows),
        *(sum(sum(r["arms"][name]["score"]["steps"]) for r in rows) for name in FIT),
    ]


def tables(data):
    cases = [(task, v, arms(blocks, v)) for task, blocks in data.items() for v in VIEWS]
    yield table(
        ["Task and View", *FIT, "S − U", "T − U", "S − T", "Blocks", "Starts", "Worst"],
        [returns(*key) for key in cases],
    )
    yield table(
        ["Task and View", *(f"Block {i}" for i in range(8))],
        [
            [
                f"{task} {view}",
                *(f"{fmean(contrast(row, 'Student')):+.3f}" for row in group),
            ]
            for task, view, group in cases
        ],
    )
    yield table(
        [
            "Task and View",
            *[f"{mode} {name}" for mode in ("Random", "Pilot") for name in FIT],
        ],
        [diagnostics(*key) for key in cases],
    )
    yield table(
        [
            "Task and View",
            *ARMS,
            "Random Check",
            "Pilot Check",
            *[f"{name} Steps" for name in FIT],
        ],
        [effort(task, v, blocks) for task, blocks in data.items() for v in VIEWS],
    )
    n = len(next(iter(data.values())))
    yield table(
        [
            "Stage",
            "Student Collection",
            "Uniform Collection",
            "Teacher Collection",
            "Pilot Collection",
            "Scoring Each Fit",
        ],
        [
            [f"Student prediction rows {label}", HALF * k, 0, 0, TEST * k, 2 * TEST * k]
            for k, label in ((1, "per block"), (n, "across blocks"))
        ],
    )
    yield table(
        ["Task", "MCTS Return", "Real Steps", "Simulated Transitions"],
        [
            [
                task,
                f"{fmean(fmean(rewards(b['teacher'])) for b in blocks):.2f}",
                *(
                    sum(b["teacher"]["work"][k] for b in blocks)
                    for k in ("roots", "transitions")
                ),
            ]
            for task, blocks in data.items()
        ],
    )


def write_rows(data, out):
    out.writerow(["task", "view", "seed", "start", *FIT])
    for task, blocks in data.items():
        for view in VIEWS:
            for block, row in zip(blocks, arms(blocks, view), strict=True):
                for i, vals in enumerate(
                    zip(*(rewards(row[name]) for name in FIT), strict=True)
                ):
                    out.writerow([task, view, block["seed"], i, *vals])


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
