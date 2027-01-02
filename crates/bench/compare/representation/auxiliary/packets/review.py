"""Compare request packets at matched visits and at a fixed transition ceiling."""

import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent))
from effort import accounting
from evidence import (
    BATCH,
    STARTS,
    TASKS,
    TEST,
    count,
    estimate,
    number,
    require,
    rewards,
    run,
    score,
    table,
)
from evidence import panel as read_panel
from forest.review import rank, setting
from horizon import D as DISCOUNTED

PANELS = {"development": 44_000_000, "replication": 45_000_000}
# The driver limits packets to one thirty-second of the visit budget.
PACKET = {"Serial": 1, "Pair": 2, "Wide": 4, "Limited": 4, "Split": 1}
CAPS = (None, 32)
KEYS = tuple(product(CAPS, PACKET))
FIXED = 128


def calls(task, row, arm, cap, roots, batches):
    trees = 2 if arm == "Split" else 1
    packet = PACKET[arm]
    ceiling = None if cap is None else cap // trees
    # Only recurrent waves can contain more than one input from a lane.
    maximum = BATCH if arm == "Limited" else BATCH * packet
    accounting(task, row, roots * trees, 128 // trees, ceiling, max_rows=maximum)
    work = row["work"]
    initial = batches * trees
    count(work["initial_batches"], initial, initial)
    count(
        work["recurrent_batches"],
        math.ceil(TASKS[task] / packet) * initial,
        work["transitions"],
    )


def check_root(task, row, trees, cap):
    width = TASKS[task]
    visits, q, priority = row["visits"], row["q"], row["priority"]
    require(len(q) == len(visits) == width, "menu size")
    for n, v in zip(visits, q, strict=True):
        count(n, trees, 128)
        number(v)
        require(1 <= v <= 16 if task == "Cart" else v <= 0, "Q")
    for p in priority:
        count(p, 0, width - 1)
    require(sorted(priority) == list(range(width)), "tie permutation")
    for key in ("native", "play", "value"):
        count(row[key], 0, width - 1)
    require((row["play"], row["value"]) == rank(visits, q, priority), "readouts")

    completed = sum(visits)
    predictions = row["predictions"]
    count(completed, trees * width, 128)
    count(predictions, trees * width, min(cap or 128, completed))
    if completed == 128:
        require(task != "Cart" or visits[0] == visits[1], "unbalanced complete root")
        return 0, 0
    require(cap is not None, "unfinished search without ceiling")
    # A stopped tree spends its entire ceiling. Each other tree spends at least one prediction per action. Split stores only the pooled counts.
    shortfall = 128 - completed
    minimum = math.ceil(shortfall / ((128 - cap) // trees))
    maximum = min(
        trees, shortfall, (predictions - trees * width) // (cap // trees - width)
    )
    require(minimum <= maximum, "infeasible interrupted tree count")
    return minimum, maximum


def check_fixed(task, arm, cap, roots, audit):
    require(len(roots) == FIXED, "fixed roots")
    calls(task, audit, arm, cap, FIXED, FIXED // BATCH)
    trees = 2 if arm == "Split" else 1
    total = Counter()
    for row in roots:
        low, high = check_root(task, row, trees, cap)
        total["minimum"] += low
        total["maximum"] += high
        total["predictions"] += row["predictions"]
        total["visits"] += sum(row["visits"])
        if trees == 1:
            flags = {
                "asymmetric": len(set(row["visits"])) > 1,
                "ties": row["q"].count(max(row["q"])) > 1,
            }
            for key, flag in flags.items():
                total[key] += flag
                total["interrupted_" + key] += bool(low) and flag
    count(audit["limited"], total["minimum"], total["maximum"])
    require(audit["work"]["transitions"] == total["predictions"], "prediction sum")
    require(audit["visits"] == total["visits"], "visit sum")
    if trees == 1:
        for key in ("asymmetric", "ties", "interrupted_asymmetric", "interrupted_ties"):
            require(audit[key] == total[key], ("wrong count", key))
    # Even ideal packing cannot mix different decisions in one call.
    minimum_calls = 0
    for i in range(0, FIXED, BATCH):
        batch = [r["predictions"] for r in roots[i : i + BATCH]]
        by_lane = math.ceil(max(batch) / PACKET[arm])
        by_limit = math.ceil(sum(batch) / BATCH) if arm == "Limited" else 0
        minimum_calls += max(by_lane, by_limit)
    require(audit["work"]["recurrent_batches"] >= minimum_calls, "fixed wave count")


def grouping(wide, limited):
    for field in ("score", "fixed", "replaced", "disagree"):
        require(wide[field] == limited[field], ("grouping change", field))
    for field in ("audit", "fixed_audit"):
        before, after = wide[field], limited[field]
        work = before["work"]
        a = work["recurrent_batches"]
        b = after["work"]["recurrent_batches"]
        # A wave with k rows costs ceil(k / BATCH) calls when split.
        extra = (work["transitions"] - a) // BATCH
        count(b, a, min(PACKET["Wide"] * a, a + extra))
        expected = dict(before, work=dict(work, recurrent_batches=b))
        require(expected == after, ("grouping work changed", field))


def ceilings(full, capped, split, *, packet=1):
    for a, b in zip(full, capped, strict=True):
        require(a["priority"] == b["priority"], "tie order under a ceiling")
        requested, spent = a["predictions"], b["predictions"]
        # A slot-aware packet cannot shrink until the free slots fall below its width. From that point on, the two searches may allocate visits differently.
        if packet > 1 and requested > 32 - packet:
            count(spent, 33 - packet, 32)
            continue
        if split:
            require(spent <= requested, "extra predictions under split ceilings")
        else:
            require(spent == min(requested, 32), "wrong use of transition ceiling")
        if spent == requested:
            require(a == b, "nonbinding limit changed the evidence")
        else:
            require(sum(b["visits"]) < 128, "missing interruption")


def validate(task, block, *, adapt_slots=False):
    count(block["diagnostic"], TEST, TEST)
    arms = {}
    for row in block["arms"]:
        cap, arm = row["cap"], row["arm"]
        require((cap, arm) in KEYS and (cap, arm) not in arms, (cap, arm))
        require(row["readout"] == "Visits", "readout")
        if cap is not None:
            count(cap, 32, 32)
        n = score(task, row["score"])
        audit = row["audit"]
        calls(task, audit, arm, cap, n, max(row["score"]["steps"]))
        count(row["replaced"], 0, n)
        count(row["disagree"], 0, min(n, audit["asymmetric"]))
        check_fixed(task, arm, cap, row["fixed"], row["fixed_audit"])
        arms[cap, arm] = row
    require(arms.keys() == set(KEYS), "deployment design")
    for cap in CAPS:
        grouping(arms[cap, "Wide"], arms[cap, "Limited"])
    for arm, width in PACKET.items():
        ceilings(
            arms[None, arm]["fixed"],
            arms[32, arm]["fixed"],
            arm == "Split",
            packet=width if adapt_slots else 1,
        )
    priorities = {
        tuple(tuple(r["priority"]) for r in arms[None, arm]["fixed"]) for arm in PACKET
    }
    require(len(priorities) == 1, "unpaired tie order")
    block["arms"] = arms


def read(raw=None):
    return {
        name: read_panel(
            STUDY,
            start,
            validate,
            Path(raw) / f"{name}.jsonl" if raw else None,
            name=name,
            xz=True,
        )
        for name, start in PANELS.items()
    }


def workload(audits):
    visits = sum(a["visits"] for a in audits)
    rows = sum(a["work"]["transitions"] for a in audits)
    batches = sum(a["work"]["recurrent_batches"] for a in audits)
    stops = sum(a["limited"] for a in audits)
    return [visits, rows, batches, f"{rows / batches:.2f}", stops]


def operating_points(data):
    for task in TASKS:
        for cap, arm in KEYS:
            groups = [
                [block["arms"][cap, arm] for block in panel[task]]
                for panel in data.values()
            ]
            rows = [row for group in groups for row in group]
            costs = workload([row["audit"] for row in rows])
            steps = sum(sum(r["score"]["steps"]) for r in rows)
            yield [
                f"{setting(task, cap)} {arm}",
                *(f"{fmean(fmean(rewards(r)) for r in group):.2f}" for group in groups),
                steps,
                sum(r["audit"]["work"]["roots"] for r in rows),
                *costs,
                f"{costs[1] / steps:.2f}",
                f"{costs[2] / steps:.2f}",
                sum(r["replaced"] for r in rows),
                sum(r["disagree"] for r in rows),
            ]


def paired(blocks, cap, plus, minus):
    means, starts = [], []
    for block in blocks:
        a, b = (rewards(block["arms"][cap, name]) for name in (plus, minus))
        diff = [x - y for x, y in zip(a, b, strict=True)]
        means.append(fmean(diff))
        starts.extend(diff)
    error = stdev(means) / math.sqrt(len(means))
    threshold = 2 * error
    mean = fmean(means)
    direction = 1 if mean > threshold else -1 if mean < -threshold else 0
    worse = sum(d < 0 for d in starts)
    worst = min(starts)
    summary = estimate(means)
    if 0 < abs(mean) < 0.0005 or 0 < error < 0.0005:
        summary = f"{mean:+.3g} ± {error:.3g}"
    return direction, [
        summary,
        f"{worse} ({worse / len(starts):.1%})",
        f"{worst:+.3g}" if 0 < abs(worst) < 0.005 else f"{worst:+.2f}",
    ]


def contrasts(data):
    for task, cap in product(TASKS, CAPS):
        for plus, minus in (("Pair", "Serial"), ("Pair", "Split"), ("Wide", "Serial")):
            fields = [setting(task, cap), f"{plus} − {minus}"]
            directions = set()
            for panel in data.values():
                sign, metrics = paired(panel[task], cap, plus, minus)
                fields.extend(metrics)
                directions.add(sign)
            label = (
                "Gain" if directions == {1} else "Loss" if directions == {-1} else "No"
            )
            yield [*fields, label]


def fixed(data):
    fields = ("visits", "q", "native", "play", "value")
    for task in TASKS:
        blocks = [b for panel in data.values() for b in panel[task]]
        for cap, arm in KEYS:
            changes = Counter()
            for b in blocks:
                reference = b["arms"][cap, "Serial"]["fixed"]
                alternative = b["arms"][cap, arm]["fixed"]
                for a, r in zip(alternative, reference, strict=True):
                    for key in fields:
                        changes[key] += a[key] != r[key]
                    delta = sum(a["visits"]) - sum(r["visits"])
                    changes["more"] += delta > 0
                    changes["fewer"] += delta < 0
                    changes["disagree"] += a["play"] != a["value"]
            yield [
                f"{setting(task, cap)} {arm}",
                *workload([b["arms"][cap, arm]["fixed_audit"] for b in blocks]),
                f"{changes['fewer']} / {changes['more']}",
                *(changes[k] for k in fields),
                changes["disagree"],
            ]


def interruptions(data):
    """Post hoc CartPole diagnostic. A difference of totals cannot identify a path."""
    for name, dataset in data.items():
        tally = Counter()
        depths, value_flips = Counter(), Counter()
        residuals = []
        for block in dataset["Cart"]:
            serial = block["arms"][32, "Serial"]["fixed"]
            pair = block["arms"][32, "Pair"]["fixed"]
            for a, b in zip(serial, pair, strict=True):
                old, new = a["play"], b["play"]
                if old == new:
                    tally["identical" if a == b else "other"] += 1
                    continue
                tally["flips"] += 1
                changed = a["value"] != b["value"]
                tally["value"] += changed
                before, after = a["visits"], b["visits"]
                if not (
                    a["predictions"] == b["predictions"]
                    and after[old] == before[old]
                    and after[new] == before[new] + 1
                ):
                    continue
                tally["extra"] += 1
                if before[old] != before[new]:
                    continue
                tally["tie"] += 1
                if a["q"][old] != b["q"][old] or a["q"][new] == b["q"][new]:
                    continue
                tally["only"] += 1
                delta = after[new] * b["q"][new] - before[new] * a["q"][new]
                residual, depth = min(
                    (abs(delta - DISCOUNTED[t]), t) for t in range(1, len(DISCOUNTED))
                )
                residuals.append(residual)
                depths[depth] += 1
                value_flips[depth] += changed
        yield [
            name.title(),
            tally["identical"],
            tally["other"],
            tally["flips"],
            tally["value"],
            tally["extra"],
            tally["tie"],
            tally["only"],
            ", ".join(f"{t} ({depths[t]}/{value_flips[t]})" for t in sorted(depths))
            or "-",
            f"{max(residuals):.3g}" if residuals else "-",
        ]


def tables(data):
    effort = ["Visits", "Predictions", "Calls", "Rows per Call", "Stops"]
    yield table(
        [
            "Policy",
            "Development",
            "Replication",
            "Steps",
            "Initial",
            *effort,
            "Rows per Step",
            "Calls per Step",
            "Overrides",
            "Readout Changes",
        ],
        operating_points(data),
    )
    yield table(
        [
            "Task and Cap",
            "Contrast",
            "Development ± SE",
            "Worse",
            "Worst Δ",
            "Replication ± SE",
            "Worse",
            "Worst Δ",
            "Both Panels",
        ],
        contrasts(data),
    )
    yield table(
        [
            "Policy",
            *effort,
            "Fewer / More Visits",
            "Counts Changed",
            "Q Changed",
            "Native Changed",
            "Visits Choice Changed",
            "Value Choice Changed",
            "Readout Changes",
        ],
        fixed(data),
    )
    yield table(
        [
            "Panel",
            "Identical",
            "Changed without Flip",
            "Flips",
            "Value Also Flipped",
            "One Extra Visit",
            "Broke Visit Tie",
            "Only New Q Changed",
            "Depth (Cases/Value Flips)",
            "Max Residual",
        ],
        interruptions(data),
    )


def write_rows(data, out):
    fields = [f"{cap or 'Full'} {arm}" for cap, arm in KEYS]
    out.writerow(["panel", "task", "seed", "start", *fields])
    for name, dataset in data.items():
        for task, blocks in dataset.items():
            for block in blocks:
                for i in range(STARTS):
                    returns = [rewards(block["arms"][k])[i] for k in KEYS]
                    out.writerow([name, task, block["seed"], i, *returns])


if __name__ == "__main__":
    run(__doc__, STUDY, read, tables, write_rows)
