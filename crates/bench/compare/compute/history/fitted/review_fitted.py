"""Pair fixed linear fitted Q with archived H14 procedures and one planner."""

import argparse
import csv
import gzip
import hashlib
import json
import statistics as st
import subprocess
import sys
import tempfile
from collections import defaultdict
from decimal import Decimal as D
from decimal import localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "triangle"
sys.path.insert(1, str(OLD))
from design_triangle import FIXED, STOPS, TASKS, N, d, jobs, ranks, require
from evidence import floats
from gates import LABELS, LIMIT, delta, losses, summary
from masked import orders
from tables import clears

sys.path.insert(1, str(HERE.parent))
from lspi.review import (
    DISCOUNT,
    close,
    decision,
    feature,
    inverse,
    multiply,
    verify_manifest,
)


def rewards(task, visible):
    """Decode the original observed payoff, in cents, for each possible bit."""
    if task == "recovery":
        return [(-18 * a, 100 - 18 * a) for a in visible]
    require(task == "throughput", "task")
    result = []
    for i, a in enumerate(visible):
        high = (0, 16, 26)[a] + 20 * (i % 2)
        result.append((high - 25 * (1 + i % 6 // 2), high))
    return result


def prefixes(ends, outcomes, payoffs):
    require(len(outcomes) == ends[1] and 0 < ends[0] < ends[1], "stopping times")
    ones = [0] * 30
    for step, bits in enumerate(outcomes, 1):
        require(type(bits) is int and 0 <= bits < 2**30, "outcomes")
        for i in range(30):
            ones[i] += (bits >> i) & 1
        if step in ends:
            yield [
                (step, (step - y) * low + y * high, y if i % 6 < 4 else 0)
                for i, (y, (low, high)) in enumerate(zip(ones, payoffs, strict=True))
            ]


def fitted(z, visible, rows, native=None):
    """Each observed state contributes to exactly one 6 by 6 Gram block."""
    groups = []
    for arm in range(3):
        ids = [i for i, a in enumerate(visible) if a == arm]
        gram = [
            [
                D(j == k) + sum(rows[i][0] * z[i][j] * z[i][k] for i in ids)
                for k in range(6)
            ]
            for j in range(6)
        ]
        inv, _ = inverse(gram)
        require(inv is not None, "singular or ill-conditioned block")
        groups.append((ids, inv))
    q = [[D(0)] * 3 for _ in rows]
    for step in range(8):
        v = list(map(max, q))
        targets = []
        for i, (n, cents, y) in enumerate(rows):
            total = D(cents) / 100
            if i % 6 < 4:
                j = i - i % 2 + 2
                total += DISCOUNT * ((n - y) * v[j] + y * v[j + 1])
            targets.append(total)
        weights = []
        for ids, inv in groups:
            rhs = [sum(z[i][k] * targets[i] for i in ids) for k in range(6)]
            weights.append(multiply(inv, rhs))
        q = [list(row) for row in zip(*(multiply(z, w) for w in weights), strict=True)]
        if native is not None:
            require(
                close(native["weights"][step], [v for block in weights for v in block]),
                "native weights",
            )
            require(native["moves"][step] == decision(q), "native decisions")
            condition, residual = native["checks"][step]
            require(
                0 < condition <= 1e10 and 0 <= residual <= 1e-11, "numerical checks"
            )
    if native is not None:
        require(
            close(native["q"], q) and native["policy"] == decision(q), "native output"
        )
    return bytes(decision(q))


def native_fits(binary, anchors, visible, outcomes, ends, task):
    """Feed the same bits to the unchanged native worker, keeping only FQI in memory."""
    tape = bytearray(anchors)
    cells = []
    for i, a in enumerate(visible):
        offset = (0, 16, 26)[a] + 20 * (i % 2)

        def cell(y, i=i, a=a, offset=offset):
            cents = (
                100 * y - 18 * a
                if task == "recovery"
                else offset - (1 - y) * 25 * (1 + i % 6 // 2)
            )
            return bytes([a, cents % 256, 255 if i % 6 >= 4 else (i // 2 + 1) * 2 + y])

        cells.append((cell(0), cell(1)))
    for step, bits in enumerate(outcomes, 1):
        for i, pair in enumerate(cells):
            tape.extend(pair[(bits >> i) & 1])
        tape.append(int(step == ends[0]) + 2 * int(step == ends[1]))
    output = subprocess.check_output([binary], input=tape)
    fits = []
    for end, line in zip(ends, output.splitlines(), strict=True):
        row = json.loads(line)
        fit = row["fits"]["FQI"]
        require(
            row["sweeps"] == end
            and fit["status"] == "ok"
            and all(len(fit[k]) == 8 for k in ("weights", "moves", "checks")),
            "native FQI",
        )
        fits.append(fit)
    return fits


def compare(task, request, raw, best, binary):
    data = raw["data"]
    visible = data["visible"]
    require(visible == [row[0] for row in orders(request["seeds"][3])], "mask")
    xs = d.e.Job(task, 0, False, request["seeds"]).support
    anchors = [int(x * 8) for x in xs]
    z = [feature(anchors[i // 6], i) for i in range(30)]
    ends = request["ends"]
    counts = prefixes(ends, data["outcomes"], rewards(task, visible))
    checks = (
        [None, None]
        if binary is None
        else native_fits(binary, anchors, visible, data["outcomes"], ends, task)
    )
    table = d.exact_table(task, xs)
    optimum = d.backward(table)[1]
    for stop, end, rows, fit, win, plans in zip(
        STOPS, ends, counts, checks, raw["model"]["windows"], data["plans"], strict=True
    ):
        require(win["end"] == end and win["copies"] == end // 14, "H14 clock")
        choice = FIXED.index(best[task, stop]["Best"])
        actions = {
            "FQI": fitted(z, visible, rows, fit),
            "Triangle": d.e.panel.policy(floats(win["online"][0], 90)),
            "Best": d.e.panel.policy(floats(win["sample"][choice], 90)),
            "Quadratic": bytes(plans[d.TABLES.index("quadratic")]),
        }
        yield (
            (task, stop),
            {
                name: d.metrics(table, optimum, policy, None, visible)
                for name, policy in actions.items()
            },
        )


def flags(values):
    return (
        int(clears(values, -0.0005)),
        int(clears(values, 0.0005)),
        int(losses(values) <= 2),
    )


def tables(cells, steps, best):
    with (OLD / "policies.tsv").open() as src:
        old = {
            (r["task"], r["stop"], r["method"]): float(r["return"])
            for r in csv.DictReader(src, delimiter="\t")
        }
    scores = [
        ["task", "stop", "method", "return", "action_regret", "hit", "unsupported"]
    ]
    pairs = [
        (
            "task",
            "stop",
            "control",
            *LABELS[4:],
            "worst_offset",
            "mean_ok",
            "gain",
            "risk_ok",
        )
    ]
    joint = [
        [
            "task",
            "control",
            "n",
            "severe_either",
            "severe_both",
            "both_means",
            "both_risks",
            "primary_pass",
        ]
    ]
    costs = [
        [
            "task",
            "histories",
            "reused_rows",
            "new_rows",
            "H14_steps",
            "H14_copies",
            "FQI_solves",
            "H14_bytes",
            "FQI_bytes",
        ]
    ]
    for task in TASKS:
        late = steps[task]
        require(len(late) == N, "histories")
        copies = sum(v // 14 for v in late)
        work = (task, N, 30 * sum(late), 0, sum(late), copies, N * 16, 227 * 4, 18 * 8)
        costs.append(work)
        by_control = defaultdict(list)
        for stop in STOPS:
            records = cells[task, stop]
            require(len(records) == N, "pairs")
            for name in ("FQI", "Triangle", "Best", "Quadratic"):
                means = tuple(
                    st.fmean(row[name][k] for row in records) for k in (0, 2, 3, 6)
                )
                scores.append((task, stop, name, *means))
                if name == "FQI":
                    continue
                method = {
                    "Best": best[task, stop]["Best"],
                    "Quadratic": "quadratic",
                }.get(name, name)
                require(
                    abs(means[0] - old[task, stop, method]) <= 1e-10, "archived control"
                )
                values = [delta(row["FQI"][0], row[name][0]) for row in records]
                worst = values.index(min(values)) + 1
                pairs.append(
                    (task, stop, name, *summary(values), worst, *flags(values))
                )
                by_control[name].append(values)
        for name, both in by_control.items():
            first, last = [
                {i for i, x in enumerate(values) if x <= -LIMIT} for values in both
            ]
            mean = all(flags(v)[0] for v in both)
            risk = all(flags(v)[2] for v in both)
            counts = (len(first | last), len(first & last))
            passes = int(mean and risk) if name == "Triangle" else "-"
            joint.append((task, name, N, *counts, int(mean), int(risk), passes))
    return {
        "policies": d.text(scores),
        "pairs": d.text(pairs),
        "summary": d.text(joint),
        "work": d.text(costs),
    }


def review(records, binary=None):
    verify_manifest(OLD / "records.sha256", records)
    identity = hashlib.sha256()
    cells = defaultdict(list)
    steps = defaultdict(list)
    best = ranks()
    with gzip.open(records / "screen.jsonl.gz", "rb") as stream, localcontext() as ctx:
        ctx.prec = 44
        for (task, offset, request), line in zip(jobs(), stream, strict=True):
            identity.update(line)
            saved, raw = json.loads(line)
            require(saved == request and len(steps[task]) + 1 == offset, "ordered jobs")
            for key, policies in compare(task, request, raw, best, binary):
                cells[key].append(policies)
            steps[task].append(request["ends"][1])
    require(
        identity.hexdigest() == (OLD / "observations.sha256").read_text().split()[0],
        "observations",
    )
    return tables(cells, steps, best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    for stem in ("lock", "protocol", "source"):
        verify_manifest(HERE / (stem + ".sha256"), HERE)
    verify_manifest(OLD / "source.sha256", HERE.parents[5])
    if args.native:
        with tempfile.TemporaryDirectory() as work:
            binary = Path(work) / "worker"
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    "-C",
                    "opt-level=3",
                    HERE.parent / "lspi/worker.rs",
                    "-o",
                    binary,
                ],
                check=True,
            )
            result = review(args.records, binary)
    else:
        result = review(args.records)
    for name, content in result.items():
        path = (args.write or HERE) / (name + ".tsv")
        if args.write:
            require(args.native, "initial results require native cross-check")
            with path.open("x") as output:
                output.write(content)
        else:
            require(path.read_text() == content, "changed " + name)
    print(result["summary"], end="")


if __name__ == "__main__":
    main()
