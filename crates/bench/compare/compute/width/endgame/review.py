# usage: review.py --records DIR [--register | --collect] [--work DIR] [--out DIR]
"""Lock two fixed caps, then score the committed comparison from both blind panels."""

import argparse
import hashlib
import statistics
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import records as data
import registration
from allocation import decisions
from evidence import upper
from inference import holm, paired
from measure import render
from plan import POOL, require
from records import BUDGETS, CAPS, HERE, PANELS
from registration import emit

BLIND = ("blind-a", "blind-b")
WORK = ("visits", "rows", "plies")
FAMILY = 20


def costs_under(a, b):
    return all(100 * a[k] <= 102 * b[k] for k in WORK)


def choose(load):
    estimates = {}
    finalists = {}
    chosen = {}
    for panel in ("dev", "validation"):
        sums = Counter()
        count = 0
        for _, games in load(panel, (0, 0)):
            for g in games:
                count += 1
                for b in BUDGETS:
                    for cap in CAPS:
                        sums[b, cap] += (
                            max(g.truth.values()) - g.truth[g.native(b, cap).action]
                        )
        for b in BUDGETS:
            for cap in CAPS:
                estimates[panel, b, cap] = sums[b, cap] / count
            ranked = sorted(CAPS, key=lambda k: (sums[b, k], -k))
            if panel == "dev":
                finalists[b] = ranked[:2]
            else:
                chosen[b] = next(k for k in ranked if k in finalists[b])
    rows = [
        (
            b,
            k,
            estimates["dev", b, k],
            int(k in finalists[b]),
            estimates["validation", b, k],
            int(chosen[b] == k),
        )
        for b in BUDGETS
        for k in CAPS
    ]
    return tuple(chosen.values()), render(
        "B cap dev finalist validation selected", rows
    )


def count_changes(row, changes):
    row.update(
        better=sum(x > 0 for x in changes),
        tied=changes.count(0),
        worse=sum(x < 0 for x in changes),
        win_to_loss=changes.count(-2),
        loss_to_win=changes.count(2),
        bad_pools=int(-2 in changes),
        good_pools=int(2 in changes),
    )
    row["worst_drop"] = max(row["worst_drop"], -min(changes))


def table(keys, fields, entries):
    return render(
        keys + " " + fields,
        [
            (*key, *(row[name] for name in fields.split()))
            for key, row in sorted(entries.items())
        ],
    )


class Study:
    def __init__(self):
        self.matrix = defaultdict(Counter)
        self.diagnostics = defaultdict(Counter)
        self.pairs = defaultdict(Counter)
        self.gains = defaultdict(list)
        self.cases = {}

    def add(self, panel, e, b, games, width):
        prefixes, long, choices = decisions(games, b, width)
        for i, (g, prefix) in enumerate(zip(games, prefixes, strict=True)):
            short = prefix.middle
            if short.solved:
                continue
            full = g.samples[b, 0, 3 * b // 2]
            delta = g.truth[full.action] - g.truth[short.action]
            allocation = i in long["prefix"]
            self.diagnostics[e, b, int(allocation)].update(
                roots=1,
                missing=int(len(short.values) < prefix.legal),
                switched=int(prefix.first != short.action),
                changed=int(full.action != short.action),
                better=int(delta > 0),
                worse=int(delta < 0),
                net=delta,
            )
        scores = {}
        for policy, outcomes in choices.items():
            row = self.matrix[e, b, policy, panel]
            scores[policy] = []
            for g, outcome in zip(games, outcomes, strict=True):
                best = max(g.truth.values())
                score = g.truth[outcome.action]
                scores[policy].append(score)
                row.update(
                    roots=1,
                    payoff=score,
                    regret=best - score,
                    hits=int(best == score),
                    wins=int(score == 1),
                    losses=int(score == -1),
                    solved=int(outcome.solved),
                    tried=outcome.tried,
                    legal=len(g.truth),
                    visits=outcome.visits,
                    rows=outcome.rows,
                    plies=outcome.plies,
                    search_ns=outcome.ns,
                )
            row["long"] += len(long.get(policy, ()))
            require(sum(o.visits for o in outcomes) <= b * POOL, "overspent pool")
        for policy in choices.keys() - {"prefix"}:
            changes = [
                x - y for x, y in zip(scores["prefix"], scores[policy], strict=True)
            ]
            gains = self.gains[e, b, policy, panel]
            row = self.pairs[e, b, policy]
            if -min(changes) > row["worst_drop"]:
                slot = changes.index(min(changes))
                self.cases[e, b, policy] = {
                    "panel": panel,
                    "pool": len(gains),
                    "slot": slot,
                    "before": choices[policy][slot].action,
                    "after": choices["prefix"][slot].action,
                    "from": scores[policy][slot],
                    "to": scores["prefix"][slot],
                }
            gains.append(sum(changes) / POOL)
            count_changes(row, changes)
            row["actions"] += sum(
                x.action != y.action
                for x, y in zip(choices["prefix"], choices[policy], strict=True)
            )
            if policy in long:
                row["reassigned"] += len(long["prefix"] ^ long[policy])

    def comparisons(self):
        require(len(self.pairs) == FAMILY, "incomplete comparison family")
        tests = {}
        for key in self.pairs:
            a, b = (self.gains[*key, p] for p in BLIND)
            tests[key] = paired(a + b)
        corrected = holm({key: result.p for key, result in tests.items()})
        checks = defaultdict(Counter)
        for (e, b, policy), row in self.pairs.items():
            key = (e, b, policy)
            test = tests[key]
            a, c = (self.gains[*key, p] for p in BLIND)
            row.update(
                gain_a=statistics.fmean(a),
                gain_b=statistics.fmean(c),
                gain=test.mean,
                lo=test.lo,
                hi=test.hi,
                p=test.p,
                holm=corrected[key],
                risk_upper=upper(row["bad_pools"], len(a) + len(c), 0.05 / FAMILY),
            )
            gain = corrected[key] < 0.05 and min(row["gain_a"], row["gain_b"]) > 0
            costs = [
                costs_under(self.matrix[e, b, "prefix", p], self.matrix[*key, p])
                for p in BLIND
            ]
            safe = row["risk_upper"] < 0.05
            passed = gain and all(costs) and safe
            row.update(
                gain_ok=int(gain),
                cost_a=int(costs[0]),
                cost_b=int(costs[1]),
                risk_ok=int(safe),
                passed=int(passed),
            )
            checks[e, b].update(
                controls=1,
                gains=int(gain),
                costs=int(all(costs)),
                risks=int(safe),
                passes=int(passed),
            )
            if policy not in ("shuffle", "legal"):
                row["reassigned"] = "-"
        for count in checks.values():
            require(count["controls"] == 5, "missing control")
            count["passed"] = int(count["passes"] == 5)
        return checks

    def report(self):
        checks = self.comparisons()
        for row in self.matrix.values():
            row["mean"] = row["payoff"] / row["roots"]
            row["mean_regret"] = row["regret"] / row["roots"]
            row["optimal"] = row["hits"] / row["roots"]
        return {
            "matrix.tsv": table(
                "empty B policy panel",
                "roots long mean mean_regret optimal wins losses solved tried legal visits rows plies search_ns",
                self.matrix,
            ),
            "paired.tsv": table(
                "empty B control",
                "gain_a gain_b gain lo hi p holm reassigned actions better tied worse worst_drop win_to_loss loss_to_win bad_pools good_pools risk_upper gain_ok cost_a cost_b risk_ok passed",
                self.pairs,
            ),
            "settings.tsv": table(
                "empty B", "controls gains costs risks passes passed", checks
            ),
            "prefix.tsv": table(
                "empty B long",
                "roots missing switched changed better worse net",
                self.diagnostics,
            ),
            "cases.tsv": table(
                "empty B control", "panel pool slot before after from to", self.cases
            ),
        }


def analyze(records, work, workers, oracle):
    salts = registration.read(records, work)
    seen, costs = set(), {}
    if work:
        emit(records / "environment.json", registration.environment(workers), True)

    def load(panel, modes):
        path = records / f"{panel}.tsv.gz"
        tasks = list(data.jobs(salts[panel], PANELS[panel], modes))
        if work:
            data.collect(work, path, tasks, workers)
        panel_cost = {}
        yield from data.pools(path, tasks, oracle, seen, panel_cost)
        costs.update({(panel, e): row for e, row in panel_cost.items()})

    widths, text = choose(load)
    registration.freeze(records, text, bool(work))
    study = Study()
    for panel in BLIND:
        for e, games in load(panel, widths):
            for b, width in zip(BUDGETS, widths, strict=True):
                study.add(panel, e, b, games, width)
    report = study.report()
    report["costs.tsv"] = table(
        "panel empty",
        "games searches visits rows plies draw_ns solve_ns search_ns",
        costs,
    )
    for name in ("registration.json", "selected.tsv", "seeds.json", "frozen.json"):
        report[name] = (records / name).read_text()
    names = sorted(
        [
            *(f"{p}.tsv.gz" for p in PANELS),
            "environment.json",
            "registration.json",
            "selected.tsv",
            "seeds.json",
            "frozen.json",
        ]
    )
    report["records.sha256"] = "".join(
        f"{hashlib.sha256((records / name).read_bytes()).hexdigest()}  {name}\n"
        for name in names
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--register", action="store_true")
    modes.add_argument("--collect", action="store_true")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if args.register or args.collect:
        require(args.work, "supply the compiled workers")
    if args.register:
        registration.register(args.records, args.work, args.seeds)
        return
    require(not args.seeds and (args.collect or not args.work), "unexpected input")
    with tempfile.TemporaryDirectory() as tmp:
        if args.collect:
            oracle = args.work / "oracle"
        else:
            oracle = Path(tmp) / "oracle"
            subprocess.run(
                [
                    "rustc",
                    "--edition=2024",
                    "-Dwarnings",
                    "-O",
                    HERE / "oracle.rs",
                    "-o",
                    oracle,
                ],
                check=True,
            )
        report = analyze(args.records, args.work, args.workers, oracle)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, text in report.items():
        emit((args.out or HERE) / name, text, bool(args.out))
    print(report["settings.tsv"], end="")


if __name__ == "__main__":
    main()
