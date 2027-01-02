"""Charge selected prefixes and check every recorded interval against perfect play."""

import argparse
import csv
import gzip
import statistics as stat
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns as now

import streams
from build import checkers
from endgame.review import costs_under, count_changes, table
from evidence import upper
from inference import holm, paired
from measure import render
from policy import BUDGETS, LEVELS, TUNE, Frame, allocate, fixed, interpolate
from registration import freeze
from streams import (
    BLIND,
    FILES,
    HERE,
    MAIN,
    META,
    PANELS,
    coin,
    emit,
    records,
    require,
)

ALPHA = 0.05 / 64
CODES = {str(3 * i + j): (i - 1, j - 1) for i in range(3) for j in range(i, 3)}
VALID = {y: {c for c, (l, h) in CODES.items() if l <= y <= h} for y in (-1, 0, 1)}
KEYS = "task B allowance"


def read_track(stream, arm, task, truth):
    b = BUDGETS[arm // 2]
    horizon = 3 * b // 2 if arm % 2 else b
    index = {a: i for i, a in enumerate(truth)}
    allowed = [VALID[y] for y in truth.values()]
    max_plies = 9 if task == "hex" else 2 * int(task) + 2
    frames = []
    for target in range(b, horizon + 1):
        tag, code, stop, v, r, p, a, bounds, q, ns = next(stream).split()
        v, r, p, a, q, ns = map(int, (v, r, p, a, q, ns))
        require(tag == "D" and int(code) == arm and a in truth, "job or action")
        solved = stop == "S"
        require(
            (solved and 0 < v <= target and truth[a] == max(truth.values()))
            or (v == target and stop == ("B" if target == horizon else "P")),
            "invalid stop",
        )
        require(0 < r <= v + 1 and r <= p <= r * max_plies and ns > 0, "work")
        if frames:
            prev = frames[-1]
            require(
                v == prev.visits + 1
                and 0 <= r - prev.rows <= 1
                and r - prev.rows <= p - prev.plies <= (r - prev.rows) * max_plies
                and ns >= prev.ns,
                "prefix",
            )
        else:
            old = a
        require(
            all(c in valid for c, valid in zip(bounds, allowed, strict=True)),
            "unsound action interval",
        )
        lo, hi = CODES[bounds[index[old]]]
        require(lo * 1_000_000 <= q <= hi * 1_000_000, "original estimate")
        lower = CODES[bounds[index[a]]][0]
        known = sum(bounds.count(c) for c in "048")
        point = Frame(a, old, lower, hi, q, known / len(bounds), v, r, p, ns, solved)
        require(truth[point.pick(True)] >= truth[old], "protection failed")
        frames.append(point)
        if solved:
            break
    return frames


def summary(points):
    return Counter(
        visits=sum(p.visits for p in points),
        rows=sum(p.rows for p in points),
        plies=sum(p.plies for p in points),
        ns=sum(p.ns for p in points),
        solved=sum(p.solved for p in points),
    )


def values(points, truth, guard):
    return [t[p.pick(guard)] for p, t in zip(points, truth, strict=True)]


def differences(new, old):
    return [x - y for x, y in zip(new, old, strict=True)]


def select(candidates, costs):
    choices = {}
    rows = []
    for task in MAIN:
        for b in BUDGETS:
            for level in LEVELS:
                key = task, b, level
                for method, names in TUNE.items():
                    dev = [candidates[*key, n, "dev"]["payoff"] for n in names]
                    val = [candidates[*key, n, "validation"]["payoff"] for n in names]
                    finalists = sorted(range(3), key=dev.__getitem__, reverse=True)[:2]
                    chosen = max(sorted(finalists), key=val.__getitem__)
                    choices[*key, method] = names[chosen]
                    for i, n in enumerate(names):
                        rows.append(
                            (
                                *key,
                                method,
                                n,
                                dev[i],
                                int(i in finalists),
                                val[i],
                                int(i == chosen),
                                "-",
                                "-",
                                "-",
                            )
                        )
                target = candidates[*key, choices[*key, "priority"], "validation"][
                    "visits"
                ]
                cap = interpolate(costs[task, b], target)
                choices[*key, "fixed"] = cap
                rows.append((*key, "fixed", "mix", "-", "-", "-", 1, *cap))
    return choices, render(
        KEYS
        + " method rule dev_total finalist validation_total selected low numerator denominator",
        rows,
    )


class Analysis:
    def __init__(self):
        self.groups = defaultdict(Counter)
        self.trials = defaultdict(Counter)
        self.tuning = defaultdict(Counter)
        self.costs = {}
        self.deployed = defaultdict(Counter)
        self.opportunities = defaultdict(Counter)
        self.risk = defaultdict(Counter)
        self.side = defaultdict(Counter)
        self.cases = {}
        self.samples = defaultdict(list)
        self.clocks = Counter()
        self.chosen = {}
        self.seen = set()

    def game(self, f, panel, job, queries, expected):
        tag, task, line, seed, leaf, order, path, own, opp, draw, solve, labels = next(
            f
        ).split()
        require(
            tag == "R" and (task, int(line), int(seed), int(leaf), order) == job,
            "wrong job",
        )
        truth = dict(tuple(map(int, p.split(":"))) for p in labels.split(","))
        require(len(truth) >= 2 and int(draw) >= 0 and int(solve) >= 0, "invalid root")
        own, opp = int(own, 16), int(opp, 16)
        require(
            (own | opp).bit_count() == (16 if task == "hex" else 64 - int(task)),
            "occupancy",
        )
        idx = len(queries)
        queries.append(f"{idx}\t{path}\n")
        expected.append((idx, own, opp, len(path.split(",")), labels))
        trials = {i: read_track(f, i, task, truth) for i in map(int, order)}
        count = sum(map(len, trials.values()))
        state = task, own, opp
        self.groups[task, panel].update(
            roots=1,
            legal=len(truth),
            mixed=int(len(set(truth.values())) > 1),
            repeats=int(state in self.seen),
            frames=count,
            bounds=count * len(truth),
            draw_ns=int(draw),
            solve_ns=int(solve),
        )
        self.seen.add(state)
        return truth, trials, coin(line)

    def scan(self, path, panel, salt, tools):
        deferred = defaultdict(lambda: ([], []))
        with gzip.open(path / f"{panel}.tsv.gz", "rt", encoding="ascii") as f:
            for task, index, jobs in streams.blocks(panel, salt):
                roots = [self.game(f, panel, job, *deferred[task]) for job in jobs]
                truth, runs, coins = zip(*roots, strict=True)
                for j, b in enumerate(BUDGETS):
                    native = [r[2 * j][0] for r in runs]
                    tracks = [r[2 * j + 1] for r in runs]
                    first = [t[0] for t in tracks]
                    full = [t[-1] for t in tracks]
                    for name, points in (
                        ("native", native),
                        ("long", first),
                        ("full", full),
                        ("zero", []),
                    ):
                        scores = (
                            values(points, truth, False)
                            if points
                            else [t[min(t)] for t in truth]
                        )
                        row = self.trials[task, b, name, panel]
                        row.update(summary(points))
                        row.update(
                            roots=8,
                            payoff=sum(scores),
                            optimal=sum(
                                s == max(t.values())
                                for s, t in zip(scores, truth, strict=True)
                            ),
                        )
                    if panel == "validation":
                        curve = self.costs.setdefault((task, b), [0] * (b // 2 + 1))
                        for d in range(len(curve)):
                            curve[d] += sum(min(t[-1].visits, b + d) for t in tracks)
                    for level in LEVELS:
                        if panel in BLIND:
                            self.blind(
                                panel,
                                (task, b, level),
                                index,
                                truth,
                                tracks,
                                native,
                                coins,
                            )
                        else:
                            self.screen(panel, (task, b, level), truth, tracks)
            require(next(f, None) is None, "extra input")
        for task, args in deferred.items():
            records.verify(tools / ("hex" if task == "hex" else "othello"), *args)

    def screen(self, panel, key, truth, tracks):
        _, b, level = key
        for rules in TUNE.values():
            for rule in rules:
                start = now()
                points = allocate(tracks, b, level, rule)
                actions = [p.pick(True) for p in points]
                self.clocks[*key, rule, panel] += now() - start
                row = self.tuning[*key, rule, panel]
                row.update(summary(points))
                row.update(
                    roots=8,
                    payoff=sum(t[a] for a, t in zip(actions, truth, strict=True)),
                )

    def blind(self, panel, key, index, truth, tracks, native, coins):
        task, b, level = key
        source = ("5" if task == "9" else task), b, level
        base = [t[0] for t in tracks]
        original = values(base, truth, False)
        control = values(native, truth, False)
        used = sum(p.visits for p in base)
        spare = 8 * b - used
        available = min(spare, b) if level == "limited" else spare
        demand = sum(t[-1].visits - t[0].visits for t in tracks)
        self.opportunities[*key, panel].update(
            pools=1,
            spare=spare,
            available=available,
            demand=demand,
            saved=int(spare > 0),
            active=int(min(available, demand) > 0),
            binding=int(demand > available),
            constrained=int(0 < available < demand),
            can_improve=sum(
                y < max(t.values()) for t, y in zip(truth, original, strict=True)
            ),
            full_switch=sum(t[-1].switch for t in tracks),
        )
        outcomes = {}
        for method in ("cycle", "priority", "one", "defer", "fixed"):
            start = now()
            if method == "fixed":
                points = fixed(tracks, coins, self.chosen[*source, method])
            else:
                mode = self.chosen[*source, method] if method in TUNE else method
                points = allocate(tracks, b, level, mode)
            routing = now() - start
            cost = summary(points)
            extra = cost["visits"] - used
            if method != "fixed":
                require(
                    extra == min(available, demand) and cost["visits"] <= 8 * b,
                    "pool budget",
                )
            for guard in (True,) if method in ("one", "defer") else (True, False):
                name = method if guard else method + "-latest"
                start = now()
                actions = [p.pick(guard) for p in points]
                self.clocks[*key, name, panel] += routing + now() - start
                scores = [t[a] for a, t in zip(actions, truth, strict=True)]
                outcomes[name] = scores
                row = self.deployed[*key, name, panel]
                row.update(cost)
                row.update(
                    roots=8,
                    payoff=sum(scores),
                    optimal=sum(
                        s == max(t.values()) for s, t in zip(scores, truth, strict=True)
                    ),
                    extra=extra,
                    over_allowance=int(extra > available),
                    over_pool=int(cost["visits"] > 8 * b),
                )
                if method in TUNE:
                    self.harm(
                        key,
                        panel,
                        index,
                        name,
                        points,
                        guard,
                        actions,
                        differences(scores, original),
                        original,
                    )
        for name in TUNE:
            for ref, previous in (("native", control), ("fixed", outcomes["fixed"])):
                changes = differences(outcomes[name], previous)
                row = self.side[*key, name, ref]
                count_changes(row, changes)
                row.update(net=sum(changes), roots=8)
        if task in MAIN:
            for method in ("cycle", "priority"):
                self.samples[*key, method, "long", panel].append(
                    (sum(outcomes[method]) - sum(original)) / 8
                )
            self.samples[*key, "priority", "cycle", panel].append(
                (sum(outcomes["priority"]) - sum(outcomes["cycle"])) / 8
            )

    def harm(self, key, panel, index, name, points, guard, actions, changes, original):
        k = (*key, name)
        row = self.risk[k]
        count_changes(row, changes)
        changed = 0
        for i, (p, a, d) in enumerate(zip(points, actions, changes, strict=True)):
            reason = p.reason()
            if guard:
                require(d >= 0, "guarded loss")
                if reason:
                    row[reason] += 1
                    row["strict"] += int(p.lower > p.upper)
                    row["equal_gain"] += int(p.lower == p.upper and d > 0)
                    row["equal_tie"] += int(p.lower == p.upper and d == 0)
            changed += int(a != p.original)
            if d < 0:
                row["win_draw"] += int(original[i] == 1 and d == -1)
                row["draw_loss"] += int(original[i] == 0)
            if d and (guard or d < 0):
                label = "gain" if guard else "decline"
                prior = self.cases.get((*k, label))
                if prior is None or (not guard and d < prior["change"]):
                    self.cases[*k, label] = {
                        "panel": panel,
                        "pool": index,
                        "slot": i,
                        "before": p.original,
                        "after": p.action,
                        "old": original[i],
                        "new": original[i] + d,
                        "change": d,
                        "old_upper": p.upper,
                        "new_lower": p.lower,
                        "visits": p.visits,
                    }
        row.update(pools=1, changes=changed, switched=int(changed > 0))

    def comparisons(self):
        tested = {}
        out = {}
        for task in MAIN:
            for b in BUDGETS:
                for level in LEVELS:
                    for method, ref in (
                        ("cycle", "long"),
                        ("priority", "long"),
                        ("priority", "cycle"),
                    ):
                        k = task, b, level, method, ref
                        margin = 0.0025 if ref == "long" else 0.0
                        a, c = (self.samples[*k, p] for p in BLIND)
                        require(len(a) == len(c) == PANELS["a"], "sample size")
                        active = sum(v != 0 for v in a + c)
                        estimate = paired([v - margin for v in a + c])
                        tested[k] = estimate.p if active >= 32 else 1.0
                        row = out[k] = {
                            "margin": margin,
                            "a": stat.fmean(a),
                            "b": stat.fmean(c),
                            "gain": stat.fmean(a + c),
                            "lo": estimate.lo + margin,
                            "hi": estimate.hi + margin,
                            "nonzero": active,
                            "p": tested[k],
                        }
                        for panel in BLIND:
                            x = self.deployed[task, b, level, method, panel]
                            y = (
                                self.deployed[task, b, level, ref, panel]
                                if ref == "cycle"
                                else self.trials[task, b, ref, panel]
                            )
                            row[f"work_{panel}"] = int(costs_under(x, y))
        require(len(tested) == 24, "test family")
        adjusted = holm(tested)
        for k, row in out.items():
            row.update(
                holm=adjusted[k],
                gain_ok=int(
                    adjusted[k] < 0.05 and min(row["a"], row["b"]) > row["margin"]
                ),
            )
        return table(
            KEYS + " method control",
            "margin a b gain lo hi nonzero p holm gain_ok work_a work_b",
            out,
        )

    def report(self, path, create):
        file = path / "clocks.tsv"
        clock_keys = KEYS + " method panel ns"
        if create:
            emit(
                file,
                render(
                    clock_keys,
                    [(*key, value) for key, value in sorted(self.clocks.items())],
                ),
                True,
            )
        with file.open() as f:
            saved = {}
            for row in csv.DictReader(f, delimiter="\t"):
                k = (
                    row["task"],
                    int(row["B"]),
                    row["allowance"],
                    row["method"],
                    row["panel"],
                )
                require(
                    k in self.clocks and k not in saved and int(row["ns"]) > 0, "clock"
                )
                saved[k] = int(row["ns"])
        require(saved.keys() == self.clocks.keys(), "clock coverage")
        for entries in (self.tuning, self.deployed, self.trials):
            for k, row in entries.items():
                row.update(
                    mean=row["payoff"] / row["roots"],
                    rate=row["optimal"] / row["roots"],
                )
                if entries is not self.trials:
                    row["policy_ns"] = saved[k]
        for k, row in self.risk.items():
            for n in ("pools", "switched"):
                high = (
                    upper(row["bad_pools"], row[n], ALPHA)
                    if k[0] in MAIN and row[n]
                    else None
                )
                row[n + "_upper"] = high if high is not None else "-"
                row[n + "_ok"] = int(high < 0.05) if high is not None else "-"
        for row in self.side.values():
            row["gain"] = row["net"] / row["roots"]
        run = "visits rows plies solved ns"
        return {
            "groups.tsv": table(
                "task panel",
                "roots legal mixed repeats frames bounds draw_ns solve_ns",
                self.groups,
            ),
            "trials.tsv": table(
                "task B method panel", "roots mean rate " + run, self.trials
            ),
            "tuning.tsv": table(
                KEYS + " rule panel", "roots mean " + run + " policy_ns", self.tuning
            ),
            "opportunities.tsv": table(
                KEYS + " panel",
                "pools saved active binding constrained spare available demand can_improve full_switch",
                self.opportunities,
            ),
            "deployment.tsv": table(
                KEYS + " method panel",
                "roots mean rate " + run + " policy_ns extra over_allowance over_pool",
                self.deployed,
            ),
            "risks.tsv": table(
                KEYS + " method",
                "pools changes switched better tied worse worst_drop old_loss new_win both draw strict equal_gain equal_tie win_draw draw_loss win_to_loss loss_to_win bad_pools good_pools pools_upper switched_upper pools_ok switched_ok",
                self.risk,
            ),
            "cases.tsv": table(
                KEYS + " method kind",
                "panel pool slot before after old new change old_upper new_lower visits",
                self.cases,
            ),
            "controls.tsv": table(
                KEYS + " method control",
                "roots gain better tied worse worst_drop win_to_loss loss_to_win bad_pools good_pools",
                self.side,
            ),
            "paired.tsv": self.comparisons(),
        }


def run(path, work, seeds, out):
    if not out:
        emit(HERE / "records.sha256", streams.hashes(path, FILES), False)
    salts = streams.register(path, work, seeds)
    study = Analysis()
    with tempfile.TemporaryDirectory() as tmp:
        programs = Path(tmp)
        checkers(programs)
        for p in ("dev", "validation"):
            if work:
                streams.collect(path, work, p, salts[p])
            study.scan(path, p, salts[p], programs)
        study.chosen, text = select(study.tuning, study.costs)
        freeze(path, text, bool(work))
        if work:
            for p in BLIND:
                streams.collect(path, work, p, salts[p])
        for p in BLIND:
            study.scan(path, p, salts[p], programs)
    report = study.report(path, bool(work))
    if work:
        streams.register(path)
    report.update({name: (path / name).read_text() for name in META})
    report["records.sha256"] = streams.hashes(path, FILES)
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for name, text in report.items():
        emit((out or HERE) / name, text, bool(out))
    print(
        "Checked",
        sum(row["bounds"] for row in study.groups.values()),
        "action intervals",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--collect", type=Path, metavar="WORK")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=Path)
    args = parser.parse_args()
    require(not args.collect or args.out, "provide --out for collection")
    require(not args.seeds or args.collect, "use --seeds with --collect")
    run(args.records, args.collect, args.seeds, args.out)
