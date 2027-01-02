"""Attribute errors after freezing each recorded one-step proposal."""

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import report
from report import require, sign

OTHER = ("bb", "pp", "within", "crossed")
CHECKS = ("single", "split", "held", *OTHER)
EXPAND = {
    "direct": "q",
    "search": "fq",
    "pooled": "pq",
    "all_ff": "ff",
    "all_pp": "pp",
    "all_within": "within",
    "all_crossed": "crossed",
}
CELLS = (
    "q",
    "fq",
    "pq",
    "tq",
    "ft",
    "tt",
    "tf",
    "ff",
    "fb",
    "bf",
    "bb",
    "pp",
    "ee",
    "oo",
)


def records(path):
    previous = report.archived()
    current = report.panel(path, report.grid(False))
    for header, trajectory in report.records(path):
        for pt in trajectory["checkpoints"]:
            key = (*header, pt["steps"])
            arms = current.pop(key)
            for name, old in previous[key].items():
                require(
                    old["policy"] == arms[name]["policy"]
                    and report.same(old, arms[name]),
                    key,
                    "archived readout changed",
                )
            audit = pt["audit"]
            require(
                set(audit["extra"])
                == set(OTHER) | {a for a in EXPAND if a.startswith("all_")},
                key,
                "wrong extra readouts",
            )
            for name, row in audit["extra"].items():
                require(
                    report.legal(key[0], row["policy"])
                    and all(math.isfinite(row[k]) for k in report.OUTCOMES),
                    key,
                    "invalid alternative",
                )
                arms[name] = row
            yield key, arms, audit
    require(not current, path, "missing checkpoints")


def losses(key, arms, audit):
    """Retain per-state contributions with true negative return effects."""
    out = {}
    for name in report.ARMS[1:]:
        for metric in report.OUTCOMES:
            recorded = audit["losses"][name][metric]
            change = arms[name][metric] - arms["direct"][metric]
            require(
                abs(recorded["change"] - change) <= report.TOL,
                key,
                "policy change mismatch",
            )
            for s, visits, cost in recorded["losses"]:
                direct = arms["direct"]["policy"]
                require(
                    0 <= s < len(direct)
                    and direct[s] != arms[name]["policy"][s]
                    and math.isfinite(visits)
                    and visits > 0
                    and math.isfinite(cost)
                    and cost < 0,
                    key,
                    "state effect mismatch",
                )
                out[name, metric, s] = cost
    return out


def observations(key, arms, audit):
    task, data, model, steps = key
    cost = losses(key, arms, audit)
    live, legal = audit["live"], audit["legal"]
    require(
        [s for s, row in enumerate(legal) if row]
        == live
        == [s for s, a in enumerate(arms["direct"]["policy"]) if a is not None],
        key,
        "state order",
    )
    for field in ("n_f", "n_b"):
        visits = audit[field]
        counts = [visits[s][a] for s in live for a in legal[s]]
        require(
            sum(map(sum, visits)) == sum(counts) == report.FIXED["batch"] * steps
            and min(counts) >= 2
            and max(counts) - min(counts) <= 1,
            key,
            "incomplete or changed coverage",
        )
    tables = audit["table"]
    require(
        set(tables) == set(CELLS) and all(len(v) == len(live) for v in tables.values()),
        key,
        "missing score table",
    )
    for i, s in enumerate(live):
        mask = legal[s]
        rows = {name: v[i] for name, v in tables.items()}
        require(
            all(
                len(v) == len(mask) and all(map(math.isfinite, v))
                for v in rows.values()
            ),
            key,
            "invalid scores",
        )
        for name, left, right in (("within", "ff", "bb"), ("crossed", "fb", "bf")):
            rows[name] = [
                (x + y) * 0.5 for x, y in zip(rows[left], rows[right], strict=True)
            ]
        for arm, name in EXPAND.items():
            scores = rows[name]
            require(
                arms[arm]["policy"][s] == mask[scores.index(max(scores))],
                key,
                f"{arm} winner changed",
            )
        a, b = (arms[name]["policy"][s] for name in ("direct", "search"))
        ia, ib = mask.index(a), mask.index(b)
        delta = {k: scores[ib] - scores[ia] for k, scores in rows.items()}
        accept = {
            "single": delta["ff"] >= 0,
            "split": min(delta["ee"], delta["oo"]) >= 0,
            "held": min(delta["ff"], delta["bb"]) >= 0,
            **{k: delta[k] >= 0 for k in OTHER},
        }
        for name, yes in accept.items():
            require(
                arms[name]["policy"][s] == (b if yes else a),
                key,
                f"{name} guard changed",
            )
        if a == b:
            continue
        root = delta["ft"] - delta["tt"]
        leaf = delta["tq"] - delta["tt"]
        interaction = delta["fq"] - delta["ft"] - delta["tq"] + delta["tt"]
        require(
            abs(root + leaf + interaction + delta["tt"] - delta["fq"]) <= report.TOL,
            key,
            "four-cell discrepancy",
        )
        yield {
            "task": task,
            "data": data,
            "model": model,
            "steps": steps,
            "state": s,
            "direct": a,
            "search": b,
            **{
                f"{field}_{name}": audit[field][s][act]
                for field in ("n_f", "n_b")
                for name, act in (("a", a), ("b", b))
            },
            **delta,
            "root_error": root,
            "leaf_error": leaf,
            "interaction": interaction,
            "evaluation_root": delta["ff"] - delta["tf"],
            "propagated": delta["tf"] - delta["tt"],
            **{f"accept_{name}": yes for name, yes in accept.items()},
            **{
                f"loss_{arm}_{metric}": cost.get((arm, metric, s), 0.0)
                for arm in ("search", "single", "split", "held")
                for metric in report.OUTCOMES
            },
        }


def partition(rows, first, second):
    labels = {
        (True, False): "root_only",
        (False, True): "leaf_only",
        (True, True): "either",
        (False, False): "both_required",
    }
    counts = dict.fromkeys(labels.values(), 0)
    for row in rows:
        counts[labels[sign(row[first]) <= 0, sign(row[second]) <= 0]] += 1
    return counts


def summaries(rows):
    for task in report.TASKS:
        for step in (*report.STEPS, "all"):
            cases = [
                r for r in rows if r["task"] == task and step in (r["steps"], "all")
            ]
            bad = [r for r in cases if sign(r["tt"]) < 0]
            good = [r for r in cases if sign(r["tt"]) > 0]
            missed = [r for r in bad if r["accept_single"]]
            yield {
                "task": task,
                "steps": step,
                "proposals": len(cases),
                "harmful": len(bad),
                "helpful": len(good),
                "ties": len(cases) - len(good) - len(bad),
                **partition(bad, "tq", "ft"),
                **{
                    f"{c}_ties": sum(sign(r[c]) == 0 for r in bad)
                    for c in ("fq", "tq", "ft")
                },
                **{f"{g}_bad": sum(r["accept_" + g] for r in bad) for g in CHECKS},
                **{
                    f"{g}_rejected_good": sum(not r["accept_" + g] for r in good)
                    for g in CHECKS
                },
                **{f"single_{k}": v for k, v in partition(missed, "tf", "ft").items()},
                **{
                    f"search_{metric}_negative": sum(
                        sign(r["loss_search_" + metric]) < 0 for r in cases
                    )
                    for metric in report.OUTCOMES
                },
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    rows = []
    for key, arms, audit in records(args.path):
        data[key] = arms
        rows.extend(observations(key, arms, audit))
    args.out.mkdir(parents=True, exist_ok=True)
    report.write(args.out, "pairs", rows)
    report.write(args.out, "attribution", summaries(rows))
    pairs = [
        (a, b)
        for a in (
            "single",
            "held",
            *OTHER,
            "all_ff",
            "all_pp",
            "all_within",
            "all_crossed",
        )
        for b in ("direct", "single", "held", "pooled")
        if a != b
    ]
    pairs.extend(
        [
            ("crossed", "within"),
            ("all_crossed", "all_within"),
            ("all_pp", "pp"),
            ("all_within", "within"),
            ("all_crossed", "crossed"),
        ]
    )
    report.write(
        args.out, "contrasts", report.descriptive(data, report.grid(False), pairs)
    )
    print(f"Matched {len(data)} checkpoints and {len(rows)} proposals")


if __name__ == "__main__":
    main()
