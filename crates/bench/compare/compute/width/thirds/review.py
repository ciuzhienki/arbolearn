"""Rebuild the paired tables from the complete trajectories, after the integrity pass."""

import argparse
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import NormalDist, fmean, median

import collect as c
import effects
import influence
import integrity
from collect import HERE, require


def original(task, mean):
    if task == "stock":
        return 1.9 * (3611 * mean - 1311) / 2300
    if task == "dispatch":
        return 1.9 * (12 * mean - 2) / 16
    return mean


def table(header, rows):
    def show(x):
        return f"{x:.9f}" if isinstance(x, float) else str(x)

    lines = [header.split(), *rows]
    require(all(len(line) == len(lines[0]) for line in lines), "report shape")
    return "".join("\t".join(map(show, line)) + "\n" for line in lines).encode()


def check_records(out):
    files = {}
    for line in (HERE / "records.sha256").read_text().splitlines():
        sha, name = line.split("  ")
        require(name not in files and Path(name).name == name, "invalid record list")
        files[name] = sha
    require(set(files) == integrity.BASE | integrity.MORE, "record list")
    for name, sha in files.items():
        require(c.digest(out / name) == sha, f"changed {name}")


class Report:
    def __init__(self):
        self.timing = defaultdict(Counter)
        self.values = defaultdict(list)
        self.pairs = defaultdict(list)
        self.support = defaultdict(list)

    def visit(self, panel, rec, histories, caps):
        task, index, _, den, (setup, permute, oracle), values, decisions = rec
        costs = self.timing[panel]
        costs.update(
            {
                "menus": 1,
                "setup": setup,
                "permute": permute,
                "oracle": oracle,
                "labels": len(values),
            }
        )
        top = max(values)
        for (b, name), (action, initial, time, _) in decisions.items():
            costs.update(
                {
                    "decisions": 1,
                    "pulls": b,
                    "steps": b * int(task in ("stock", "dispatch")) * 2,
                    "initial": initial,
                    "subsequent": b * initial,
                    "time": time,
                }
            )
            if panel not in ("a", "b"):
                continue
            trace, pick = histories[b, name]
            counts = Counter(i for i, _ in trace)
            best = max(values[i] for i in counts)
            v = values[pick]
            self.values[task, b, name].append(
                (
                    (top - v) / den,
                    (top - best) / den,
                    (best - v) / den,
                    v / den,
                    len(counts),
                    counts[pick],
                    int(v == top),
                    int(best == top),
                    int(pick < 16),
                    time,
                )
            )
            if name == "B3":
                self.support[task, b].append(influence.diagnostic(b, rec, histories))
                continue
            a = histories[b, "B3"][1]
            change = values[a] - v
            self.pairs[panel, task, b, name].append((change, den, index, a, pick))

    def costs(self, out):
        times = {
            **json.loads((out / "dev.json").read_bytes()),
            **json.loads((out / "blind.json").read_bytes()),
        }
        for panel, x in self.timing.items():
            t = times[panel]
            names = [
                "menus",
                "labels",
                "decisions",
                "pulls",
                "steps",
                "initial",
                "subsequent",
                "setup",
                "permute",
                "oracle",
                "time",
            ]
            yield [
                panel,
                *(x[k] for k in names),
                t["worker_ns"],
                t["prepare_ns"],
                t["compress_write_ns"],
                t.get("selection_ns", 0),
            ]

    def quality(self):
        for task in c.WIDTHS:
            for b in c.BUDGETS:
                for name in c.METHODS:
                    rows = self.values[task, b, name]
                    (
                        regret,
                        omitted,
                        inside,
                        reward,
                        distinct,
                        votes,
                        solved,
                        included,
                        early,
                        t,
                    ) = zip(*rows, strict=True)
                    payoff = fmean(reward)
                    require(len(rows) == 256, "outcome count")
                    yield [
                        task,
                        b,
                        name,
                        len(rows),
                        payoff,
                        original(task, payoff),
                        fmean(regret),
                        fmean(omitted),
                        fmean(inside),
                        sum(solved),
                        sum(included),
                        sum(early),
                        fmean(distinct),
                        fmean(votes),
                        int(name not in ("B3", "ASH", "Cycle")),
                        b * int(task in ("stock", "dispatch")) * 2,
                        fmean(t),
                        median(t),
                        sorted(t)[ceil(0.95 * len(t)) - 1],
                    ]

    def compare(self):
        for b in c.BUDGETS:
            for name in effects.CONTROLS:
                yield effects.verdict(self.pairs, b, name, c.WIDTHS)

    def detail(self):
        for task in c.WIDTHS:
            for b in c.BUDGETS:
                for name in effects.CONTROLS:
                    left, right = [self.pairs[p, task, b, name] for p in ("a", "b")]
                    records = left + right
                    x = [d / q for d, q, *_ in records]
                    worst = min(range(len(x)), key=x.__getitem__)
                    _, _, index, a, pick = records[worst]
                    yield [
                        task,
                        b,
                        name,
                        len(x),
                        fmean(x),
                        fmean(x[:128]),
                        fmean(x[128:]),
                        sum(v > 0 for v in x),
                        x.count(0),
                        sum(v < 0 for v in x),
                        sum(i != j for *_, i, j in records),
                        *effects.harms(left),
                        *effects.harms(right),
                        min(x),
                        "a" if worst < 128 else "b",
                        index,
                        a,
                        pick,
                    ]

    def widths(self):
        """Descriptive paired contrasts selected after the original screen."""
        z = NormalDist().inv_cdf(1 - 0.05 / 60)
        for b in c.BUDGETS:
            for left, right in (
                ("Adaptive", "T16"),
                ("Tuned", "T16"),
                ("Tuned", "Adaptive"),
            ):
                for task in ("all", *c.WIDTHS):
                    tasks = list(c.WIDTHS) if task == "all" else [task]
                    groups = []
                    lost = won = 0
                    for label in tasks:
                        for panel in ("a", "b"):
                            x = self.pairs[panel, label, b, left]
                            y = self.pairs[panel, label, b, right]
                            values = []
                            for u, v in zip(x, y, strict=True):
                                require(u[1:4] == v[1:4], "unpaired controls")
                                d = v[0] - u[0]
                                values.append(d / u[1])
                                lost += 10 * d < -u[1]
                                won += 10 * d > u[1]
                            groups.append(values)
                    avg, se, _, _ = effects.screen(groups)
                    n = 128 * len(groups)
                    count = sum(x != 0 for row in groups for x in row)
                    ms = [
                        fmean(
                            x[-1]
                            for family in tasks
                            for x in self.values[family, b, method]
                        )
                        for method in (left, right)
                    ]
                    yield [
                        task,
                        b,
                        left,
                        right,
                        n,
                        count,
                        avg,
                        se,
                        avg - z * se,
                        avg + z * se,
                        fmean(map(fmean, groups[::2])),
                        fmean(map(fmean, groups[1::2])),
                        lost,
                        won,
                        min(map(min, groups)),
                        ms[0] / ms[1],
                    ]

    def tables(self, out):
        return {
            "selection.tsv": (out / "selection.tsv").read_bytes(),
            "costs.tsv": table(
                "panel menus labels decisions pulls dynamic_steps native_initial native_subsequent setup_ns permute_ns oracle_ns decision_ns worker_ns prepare_ns compress_write_ns selection_ns",
                self.costs(out),
            ),
            "quality.tsv": table(
                "task budget method n return original_return regret omitted within n_optimal n_includes_optimum n_picks_first16 distinct winner_pulls initial_rows dynamic_steps mean_ns median_ns p95_ns",
                self.quality(),
            ),
            "screen.tsv": table(
                "budget control nonzero panel_a panel_b mean se lo hi min_family max_upper failed",
                self.compare(),
            ),
            "widths.tsv": table(
                "task budget method reference n nonzero mean se lo hi panel_a panel_b harm reverse worst time_ratio",
                self.widths(),
            ),
            "reach.tsv": table(
                "task budget n touched level promoted_after max_slots max_draws latest n_omits_best_seen inaccessible_gap remaining_gap matched_outside harm_outside harm_inside",
                influence.rows(self.support),
            ),
            "pairs.tsv": table(
                "task budget control n mean a b wins ties losses disagreements harm_a reverse_a upper_a harm_b reverse_b upper_b worst panel index b3_pick other_pick",
                self.detail(),
            ),
        }


def compare(target, tables, fresh=False):
    for filename, raw in tables.items():
        expected = (target / filename).read_bytes()
        if fresh and filename in ("costs.tsv", "quality.tsv", "widths.tsv"):
            cutoff = {"costs.tsv": 8, "quality.tsv": 3, "widths.tsv": 1}[filename]

            def stable(payload, cutoff=cutoff):
                return [line.split(b"\t")[:-cutoff] for line in payload.splitlines()]

            require(stable(expected) == stable(raw), filename)
        else:
            require(raw == expected, filename)


def review(out, export=None, fresh=False):
    if not fresh:
        check_records(out)
    report = Report()
    integrity.inspect(out, visit=report.visit)
    tables = report.tables(out)
    if export:
        export.mkdir()
        for filename, raw in tables.items():
            (export / filename).write_bytes(raw)
    else:
        compare(HERE, tables, fresh)
    if not fresh:
        check_records(out)
    print("Verified", ", ".join(tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path)
    mode.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    review(args.records, args.export, args.fresh)
