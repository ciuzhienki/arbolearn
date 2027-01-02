# usage: python3 -BS follow.py --records DIR [--retrained | --write DIR]
"""Descriptive comparisons on the screened fits, after inspecting their outcomes."""

import argparse
import hashlib
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

POST = Path(__file__).resolve().parent
sys.path.insert(1, str(POST.parent))
import design_lag as d
import gates
import recheck
from design_lag import CLOCKS, HERE, e, require
from evidence import f32, floats, forecast, next_picks, witnesses


def predictions(task, obj, raw):
    online = witnesses(raw["arms"])
    xs = e.Job(task, 0, False, obj["seeds"]).support
    batches = raw["data"]["outcomes"]
    visible = raw["data"]["visible"]
    for j, arm in enumerate(raw["arms"]):
        next_picks(arm, online[j], xs, batches)
        for t, _, target in arm["trace"]:
            if t == len(batches):
                continue
            q = tuple(forecast(online[j][t], xs))
            frozen = tuple(forecast(floats(target, 227), xs))
            greedy = e.panel.policy(q)
            for i, a in enumerate(visible):
                y = (batches[t] >> i) & 1
                r = (
                    0.16 * a
                    - 0.06 * (a == 2)
                    + 0.20 * (i % 2)
                    - (1 - y) * (0.25 + 0.25 * (i // 2 % 3))
                    if task == "throughput"
                    else y - 0.18 * a
                )
                branch = i - i % 2 + 2 + y
                values = []
                for model in (frozen, q):
                    goal = f32(r)
                    if i % 6 < 4:
                        goal = f32(
                            goal + f32(f32(0.95) * model[branch * 3 + greedy[branch]])
                        )
                    values.append(f32(q[3 * i + a] - goal))
                yield CLOCKS[j], t, i, *values


def selected():
    result = {}
    codes = {d.gridname(pair): pair for pair in d.GRID}
    for line in (HERE / "selected.tsv").read_text().splitlines()[1:]:
        task, n, *chosen, planner = line.split()
        result[task, int(n)] = (
            [(c, 0) for c in (5, 4, 3, 2, 6)] + [codes[name] for name in chosen],
            d.TABLES.index(planner),
        )
    return result


def policies(task, request, raw, changes):
    xs = e.Job(task, 0, False, request["seeds"]).support
    table = d.exact_table(task, xs)
    values = []
    for i, recipe in enumerate(request["recipe"]):
        streams = [iter(arm["windows"][i]["predictions"]) for arm in raw["arms"]]
        scores = {}
        for name, (arm, _) in zip(d.NAMES, recipe, strict=True):
            actions = e.panel.policy(floats(next(streams[arm]), 90))
            mean = d.forward(table, actions)
            require(
                abs(st.fmean(d.backward(table, actions)[0]) - mean) < 1e-12,
                "return check",
            )
            scores[name] = mean
        values.append(scores)
        for name in ("S", "M", "F", "H28"):
            changes[task, str(d.BUDGETS[i]), name + "*", name + "_U"].append(
                gates.delta(scores[name + "*"], scores[name + "_U"])
            )
    for name in d.NAMES[:5]:
        changes[task, name, "672", "336"].append(
            gates.delta(values[1][name], values[0][name])
        )


def analyze(folder, *, retrained=False):
    probes = defaultdict(list)
    changes = defaultdict(list)
    study = recheck.Review(folder, d.digest(HERE / "source.sha256"), retrained)
    for stage, roots in zip(
        ("development", "screen"),
        d.seedset(HERE, ("development", "screen")),
        strict=True,
    ):
        study.metadata(stage, roots)
        identity = hashlib.sha256()
        for task, req, _, raw, _, line in recheck.read(
            folder, stage, roots, study.fixed
        ):
            identity.update(line.encode())
            if stage == "screen":
                policies(task, req, raw, changes)
            if not req["witness"]:
                continue
            middle = {}
            for clock, t, i, active, instant in predictions(task, req, raw):
                for method, error in (("actual", active), ("immediate", instant)):
                    probes[task, method, "early" if t <= 42 else "late"].append(
                        abs(error)
                    )
                if t == 28 and i % 6 < 4:
                    if clock == "M":
                        middle[i] = active
                    elif clock in ("S", "E"):
                        probes[task, "residual_vs_M", clock].append(
                            abs(active - middle[i])
                        )
        study.identities.append(f"{identity.hexdigest()}  {stage}.jsonl\n")
        study.fixed = selected()
        study.output["selected.tsv"] = (HERE / "selected.tsv").read_text()
    require(
        "".join(study.identities) == (HERE / "observations.sha256").read_text(),
        "observations changed",
    )
    require(
        all(len(v) == 128 for v in changes.values()) and len(changes) == 26,
        "paired fits",
    )
    rows = [("task", "selection", "slice", "n", "above_one", "mean_abs", "peak_abs")]
    for key, values in probes.items():
        rows.append(
            (
                *key,
                len(values),
                sum(v > 1 for v in values),
                st.fmean(values),
                max(values),
            )
        )
    contrasts = [
        ("task", "fixed", *gates.LABELS[2:]),
        *((*key, *gates.summary(values)) for key, values in changes.items()),
    ]
    return {"probe.tsv": d.text(rows), "history.tsv": d.text(contrasts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path)
    mode.add_argument(
        "--retrained",
        action="store_true",
        help="allow one newly compiled worker for both panels",
    )
    args = parser.parse_args()
    tables = analyze(args.records, retrained=args.retrained)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, content in tables.items():
            (args.write / name).write_text(content)
    else:
        recheck.compare(tables, POST, False)
    print(tables["history.tsv"], end="")
