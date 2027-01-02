"""Recompute matched return, trajectory, and teacher comparisons."""

from statistics import fmean

from evidence import ARMS, HERE, TEST, VIEWS, estimate, read, rewards, run, table


def paired(rows, view, candidate="Motion", control="Policy"):
    for block in rows:
        arms = block["students"][view]
        pairs = zip(rewards(arms[candidate]), rewards(arms[control]), strict=True)
        yield [x - y for x, y in pairs]


def comparisons(task, blocks):
    for view in VIEWS:
        means = [
            fmean(fmean(rewards(r["students"][view][k])) for r in blocks) for k in ARMS
        ]
        by_start = list(paired(blocks, view))
        diffs = list(map(fmean, by_start))
        flat = [d for row in by_start for d in row]
        yield [
            f"{task} {view}",
            *(f"{score:.2f}" for score in means),
            estimate(diffs),
            f"{sum(x > 0 for x in diffs)}/{sum(x < 0 for x in diffs)}",
            f"{sum(x > 0 for x in flat)}/{sum(x < 0 for x in flat)}",
            f"{min(flat):.2f}",
        ]


def diagnostic(task, blocks):
    for view in VIEWS:

        def metric(arm, field, view=view):
            return fmean(
                row["students"][view][arm]["curve"][-1]["metrics"][field]
                for row in blocks
            )

        arms = ("Policy", "Motion")
        yield [
            f"{task} {view}",
            *(f"{metric(arm, 'correct') * 100 / TEST:.2f}" for arm in arms),
            *(f"{metric(arm, 'ce'):.4f}" for arm in arms),
            *(
                f"{metric(arm, 'mse'):.4f}"
                for arm in ("Motion", "Shuffled", "Position")
            ),
        ]


def references(task, blocks):
    paths = [d["labels"]["diagnostic"]["paths"] for d in blocks]
    return [
        task,
        f"{fmean(fmean(d['uniform']['rewards']) for d in blocks):.2f}",
        f"{fmean(fmean(rewards(d['teacher'])) for d in blocks):.2f}",
        sum(d["labels"]["switches"] for d in blocks),
        *(sum(x[k] for x in paths) for k in ("equal_q", "lower_q", "shorter")),
        *(f"{fmean(x[k][0] - x[k][1] for x in paths):+.4f}" for k in ("q", "length")),
    ]


def charges(task, blocks):
    def calls(stage):
        return sum(d["labels"][stage]["counts"]["transitions"] for d in blocks)

    return [
        task,
        *(calls(stage) for stage in ("train", "diagnostic", "reversed")),
        *(
            sum(d["teacher"]["work"][key] for d in blocks)
            for key in ("roots", "transitions")
        ),
        *(
            sum(
                sum(block["students"][view][k]["score"]["steps"])
                for block in blocks
                for view in VIEWS
            )
            for k in ARMS
        ),
    ]


def tables(data):
    yield table(
        ["Task and View", *ARMS, "Effect ± SE", "Blocks", "Starts", "Worst"],
        (row for task, blocks in data.items() for row in comparisons(task, blocks)),
    )
    yield table(
        [
            "Task and View",
            "Accuracy",
            "Joint Accuracy",
            "CE",
            "Joint CE",
            "Motion MSE",
            "Shuffled MSE",
            "Position MSE",
        ],
        (row for task, blocks in data.items() for row in diagnostic(task, blocks)),
    )
    yield table(
        [
            "Task",
            "Random",
            "Teacher",
            "Switches",
            "Equal Q",
            "Below Max Q",
            "Shorter",
            "Q Gap",
            "Length Gap",
        ],
        (references(task, blocks) for task, blocks in data.items()),
    )
    yield table(
        [
            "Task",
            "Train",
            "Check",
            "Reverse",
            "Teacher Steps",
            "Teacher Simulations",
            *ARMS,
        ],
        (charges(task, blocks) for task, blocks in data.items()),
    )


def write_rows(data, out):
    out.writerow(["task", "view", "seed", "start", "difference"])
    for task, blocks in data.items():
        for view in VIEWS:
            for rec, delta in zip(blocks, paired(blocks, view), strict=True):
                for start, diff in enumerate(delta):
                    if diff < 0:
                        out.writerow([task, view, rec["seed"], start, diff])


if __name__ == "__main__":
    run(__doc__, HERE, read, tables, write_rows, "losses")
