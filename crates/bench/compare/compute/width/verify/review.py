"""Select a fixed cap, replay placements, and audit hidden changes in expected payoff."""

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns as now

import jobs
from actions import CAPS, PLACEMENTS, RULES, allocate, decide
from evidence import upper
from frames import AUDIT, BUDGETS, load
from inference import holm, paired
from jobs import BLIND, FILES, HERE, META, PANELS, emit, hashes, require
from measure import render

LAWS = ("uniform", "corners")
ALPHA = 0.049 / 96
COST = "roots visits extra_visits rows extra_rows solved selected proposals changes search_ns model_ns pairs steps verify_ns place_ns decide_ns"
TALLY = "roots changes gain win_loss loss_win win_draw draw_loss draw_win loss_draw certain unclear pools changed_pools certain_pools possible_pools"
PHYSICAL = "roots repeats draw_steps draw_ns searches visits rows solved proposals search_ns model_ns verify_pairs verify_steps verify_ns uniform_pairs uniform_steps uniform_ns corners_pairs corners_steps corners_ns"


def table(keys, fields, data):
    return render(
        keys + " " + fields,
        [
            (*k, *(v.get(name, 0) for name in fields.split()))
            for k, v in sorted(data.items())
        ],
    )


def measure(tracks, assigned, picks, target):
    for i, (run, pick) in enumerate(zip(tracks, picks, strict=True)):
        active = i in assigned
        prefix = run.end if active else run.base
        target.update(
            roots=1,
            selected=int(active),
            proposals=int(active and run.proposed),
            changes=int(pick.switch),
            solved=prefix.solved,
            rows=prefix.rows,
            visits=prefix.visits,
            extra_visits=prefix.visits - run.base.visits,
            extra_rows=prefix.rows - run.base.rows,
            search_ns=prefix.ns,
            model_ns=prefix.model_ns,
            pairs=pick.pairs,
            steps=pick.steps,
            verify_ns=pick.ns,
        )


def classify(tracks, picks, law, summary, case):
    """Keep evaluation outside the controller. An unchanged move has zero paired difference."""
    count = 0
    certain = unclear = False
    gain = 0
    for slot, (run, pick) in enumerate(zip(tracks, picks, strict=True)):
        if not pick.switch:
            continue
        count += 1
        audit = run.audit[law]
        first, last = audit[0], audit[-1]
        flag = last.severity
        certain |= flag == 1
        unclear |= flag == 0
        h = first.counts
        gain += first.net
        summary.update(
            win_loss=h[6],
            loss_win=h[2],
            win_draw=h[7],
            draw_loss=h[3],
            draw_win=h[5],
            loss_draw=h[1],
            certain=int(flag == 1),
            unclear=int(flag == 0),
        )
        if case:
            case(slot, run, pick, first, last)
    summary.update(
        roots=8,
        changes=count,
        pools=1,
        changed_pools=int(count > 0),
        certain_pools=int(certain),
        possible_pools=int(certain or unclear),
        gain=gain / AUDIT[0],
    )
    return gain / (8 * AUDIT[0])


def choose(values):
    selected = {}
    rows = []
    for b in BUDGETS:

        def avg(panel, n, b=b):
            return values[panel, b, n]["gain"] / (PANELS[panel] * 8)

        final = sorted(CAPS, key=lambda n: (-avg("dev", n), n))[:2]
        best = max(avg("validation", n) for n in final)
        selected[b] = min(n for n in final if avg("validation", n) >= best - 0.001)
        for n in CAPS:
            rows.append(
                (
                    b,
                    n,
                    avg("dev", n),
                    int(n in final),
                    avg("validation", n),
                    int(n == selected[b]),
                )
            )
    return selected, render("B cap dev finalist validation selected", rows)


def limits(row):
    risks = []
    for n in (row["pools"], row["changed_pools"]):
        risks.append(upper(row["possible_pools"], n, ALPHA) if n else None)
    return *risks, int(all(x is not None and x < 0.05 for x in risks))


class Study:
    def __init__(self):
        self.seen = set()
        self.clock = defaultdict(Counter)
        self.physical = defaultdict(Counter)
        self.tune = defaultdict(Counter)
        self.quality = defaultdict(Counter)
        self.cost = defaultdict(Counter)
        self.samples = defaultdict(list)
        self.examples = {}

    def play(self, k, tracks, placement, rule, cap):
        start = now()
        assign = allocate(tracks, placement)
        placed = now()
        picks = [decide(t, i in assign, rule, cap) for i, t in enumerate(tracks)]
        finished = now()
        self.clock[k].update(place_ns=placed - start, decide_ns=finished - placed)
        measure(tracks, assign, picks, self.cost[k])
        return picks

    def select(self, records, salts):
        for panel in ("dev", "validation"):
            for _, pool in load(records, salts[panel], panel, self.seen, self.physical):
                for b, tracks in pool.items():
                    for cap in CAPS:
                        k = panel, b, "full", "fixed", cap
                        picks = self.play(k, tracks, "full", "fixed", cap)
                        classify(tracks, picks, 0, self.tune[panel, b, cap], None)
        return choose(self.tune)

    def examples_for(self, key, panel, index):
        def track(slot, run, pick, first, last):
            for kind in ("worst", "possible") if last.severity >= 0 else ("worst",):
                k = *key, kind
                if k not in self.examples or self.examples[k][0] > first.net:
                    self.examples[k] = (
                        first.net,
                        panel,
                        index,
                        slot,
                        run.base.move,
                        run.end.move,
                        pick.pairs,
                        first.net / first.n,
                        last.net / last.n,
                        last.n,
                        last.severity,
                    )

        return track

    def blind(self, path, salts, selected):
        for panel in BLIND:
            for i, pool in load(path, salts[panel], panel, self.seen, self.physical):
                for b, tracks in pool.items():
                    cap = selected[b]
                    for name in PLACEMENTS:
                        for rule in RULES:
                            k = panel, b, name, rule, cap
                            picks = self.play(k, tracks, name, rule, cap)
                            for law, label in enumerate(LAWS):
                                key = b, name, rule, label
                                gain = classify(
                                    tracks,
                                    picks,
                                    law,
                                    self.quality[key],
                                    self.examples_for(key, panel, i),
                                )
                                if not law:
                                    self.samples[panel, b, name, rule].append(gain)

    def timing(self, path, create):
        cols = "panel B placement rule cap"
        name = path / "replay.tsv"
        if create:
            emit(name, table(cols, "place_ns decide_ns", self.clock), True)
        with name.open() as stream:
            require(
                next(stream).split() == cols.split() + ["place_ns", "decide_ns"],
                "clock headers",
            )
            seen = set()
            for p, b, place, rule, n, x, y in csv.reader(stream, delimiter="\t"):
                k = p, int(b), place, rule, int(n)
                require(
                    k in self.cost and k not in seen and min(int(x), int(y)) > 0,
                    "clock key",
                )
                seen.add(k)
                self.cost[k].update(place_ns=int(x), decide_ns=int(y))
            require(seen == self.cost.keys(), "clock count")

    def quality_table(self):
        rows = []
        for key, row in sorted(self.quality.items()):
            high, cond, ok = limits(row)
            base = [
                row[name] if name != "gain" else row[name] / row["roots"]
                for name in TALLY.split()
            ]
            rows.append((*key, *base, high, cond if cond is not None else "-", ok))
        require(len(rows) == 48, "risk family")
        return render(
            "B placement rule law " + TALLY + " upper conditional risk_ok", rows
        )

    def tests(self, selected):
        tested = {}
        data = {}
        for b in BUDGETS:
            full = self.quality[b, "full", "sequential", "uniform"]
            gap = self.quality[b, "gap", "sequential", "uniform"]
            for test in ("gain", "latest", "fixed", "slots"):
                a = {}
                limit = True
                comparable = True
                offset = {"gain": -0.001, "fixed": 0.001}.get(test, 0.0)
                for p in BLIND:
                    left = "gap" if test == "slots" else "full"
                    first = self.samples[p, b, left, "sequential"]
                    if test == "gain":
                        other = [0.0] * len(first)
                    else:
                        name, rule = (
                            ("slots", "sequential")
                            if test == "slots"
                            else ("full", test)
                        )
                        other = self.samples[p, b, name, rule]
                    require(len(first) == PANELS[p], "panel size")
                    a[p] = [x - y for x, y in zip(first, other, strict=True)]
                    if test in ("fixed", "slots"):
                        x = self.cost[p, b, left, "sequential", selected[b]]
                        y = self.cost[p, b, name, rule, selected[b]]
                        if test == "fixed":
                            limit &= x["steps"] * 100 <= y["steps"] * 90
                        else:
                            limit &= x["rows"] * 100 <= y["rows"] * 102
                            comparable &= x["steps"] * 100 <= y["steps"] * 102
                values = a["a"] + a["b"]
                est = paired([x + offset for x in values])
                nz = sum(x != 0 for x in values)
                k = b, test
                tested[k] = est.p if nz >= 32 else 1.0
                av = statistics.fmean(a["a"]) + offset
                bv = statistics.fmean(a["b"]) + offset
                data[k] = (
                    av,
                    bv,
                    est,
                    nz,
                    limits(gap if test == "slots" else full)[2],
                    int(limit),
                    int(comparable),
                )
        require(len(tested) == 8, "test family")
        adjusted = holm(tested)
        rows = []
        passed = {}
        for k, (x, y, e, nz, risk, cost, steps) in data.items():
            b, test = k
            ok = int(min(x, y) > 0 and adjusted[k] < 0.05 and risk and cost)
            if test == "fixed":
                ok *= passed[b, "gain"]
            passed[k] = ok
            rows.append(
                (
                    *k,
                    x,
                    y,
                    e.mean,
                    e.lo,
                    e.hi,
                    nz,
                    tested[k],
                    adjusted[k],
                    risk,
                    cost,
                    steps if test == "slots" else "-",
                    ok,
                )
            )
        return render(
            "B contrast a b value lo hi nonzero p holm risk_ok cost_ok steps_ok passed",
            rows,
        )

    def placement(self, selected):
        rows = []
        for b in BUDGETS:
            for panels in (("a",), ("b",), BLIND):
                amounts = {}
                for place in PLACEMENTS:
                    metric = amounts[place] = Counter()
                    for p in panels:
                        metric.update(self.cost[p, b, place, "sequential", selected[b]])
                        metric["gain"] += (
                            sum(self.samples[p, b, place, "sequential"]) * 8
                        )
                gap, slots, full = (amounts[x] for x in ("gap", "slots", "full"))
                steps = gap["steps"] - slots["steps"]
                net = gap["gain"] - slots["gain"]
                rows.append(
                    (
                        b,
                        "".join(panels),
                        gap["extra_rows"] / full["extra_rows"]
                        if full["extra_rows"]
                        else "-",
                        gap["gain"] / full["gain"] if full["gain"] > 0 else "-",
                        net,
                        steps,
                        net / steps if steps > 0 else "-",
                    )
                )
        return render(
            "B panels gap_full_calls gap_full_gain net_vs_slots extra_steps per_extra_step",
            rows,
        )

    def tables(self, selected):
        cases = [(*k, *row[1:]) for k, row in sorted(self.examples.items())]
        return {
            "collection.tsv": table("panel B", PHYSICAL, self.physical),
            "work.tsv": table("panel B placement rule cap", COST, self.cost),
            "quality.tsv": self.quality_table(),
            "paired.tsv": self.tests(selected),
            "placement.tsv": self.placement(selected),
            "cases.tsv": render(
                "B placement rule law type panel pool slot old new pairs first final n severity",
                cases,
            ),
        }


def run(path, work, out, seeds, workers, bundle, folder):
    require(
        not (folder and work) and (not bundle or work),
        "incompatible collection arguments",
    )
    create = bool(work or folder)
    require(
        not create or out is not None, "fresh collection needs a new output directory"
    )
    require(not seeds or work, "seed file only for new runs")
    if not create:
        emit(HERE / "records.sha256", hashes(path, FILES), False)
    salts, (weights, _, _) = jobs.register(path, work, seeds, bool(folder))
    if work:
        for p in ("dev", "validation"):
            jobs.collect(path, work, weights, salts[p], p, workers)
    study = Study()
    selected, summary = study.select(path, salts)
    jobs.lock(path, summary, bool(work))
    if bundle:
        jobs.export(path, work, weights, salts, bundle)
        return
    if folder:
        jobs.receive(path, folder)
    if work:
        for p in BLIND:
            jobs.collect(path, work, weights, salts[p], p, workers)
    study.blind(path, salts, selected)
    study.timing(path, create)
    if create:
        out.mkdir(exist_ok=False, parents=True)
    result = study.tables(selected)
    result.update({m: (path / m).read_text() for m in META})
    result["records.sha256"] = hashes(path, FILES)
    for name, text in result.items():
        emit((out if create else HERE) / name, text, create)


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--records", required=True, type=Path)
    options.add_argument("--collect", type=Path)
    options.add_argument("--seeds", type=Path)
    options.add_argument("--out", type=Path)
    options.add_argument("--workers", type=int, default=1)
    options.add_argument("--export", type=Path)
    options.add_argument("--receive", type=Path)
    args = options.parse_args()
    run(
        args.records,
        args.collect,
        args.out,
        args.seeds,
        args.workers,
        args.export,
        args.receive,
    )
