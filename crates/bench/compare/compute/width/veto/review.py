"""Freeze the accepted switches, run both audits, and rebuild the five comparisons."""

import argparse
import csv
import gzip
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns as now

import front
import policy
from evidence import upper
from front import BLIND, FILES, HERE, META, SIZE, emit, hashes, require
from measure import render
from policy import LAWS, METHODS, PAID

ALPHA = 0.049 / 5
VOTES = ("uniform", "split", "shuffle")
MARGINS = {"base": -0.0003, "edge": 0.0}
WORK = "pools visits rows proposals schedule_ns moves partial pairs low_ns high_ns histories history_moves history_ns extra_steps extra_pairs discarded edge_blocks extra_ns decision_ns"
QUALITY = "pools gain switches changed certain possible certain_pools possible_pools last_pools win_loss loss_win win_draw draw_loss draw_win loss_draw all_upper changed_upper safe"
COMMON = "roots repeats draw_steps draw_ns visits rows search_ns model_ns solved proposals verify_pairs verify_steps verify_ns"
PROBES = "histories history_moves history_ns short redraw_steps redraw_ns blocks block_steps partial block_pairs block_ns uniform_pairs uniform_steps uniform_ns edge_pairs edge_steps edge_ns"


def table(keys, fields, data):
    return render(
        keys + " " + fields,
        [(*k, *(row[f] for f in fields.split())) for k, row in sorted(data.items())],
    )


def limits(row):
    n, k = row["pools"], row["changed"]
    x = row["possible_pools"]
    a = upper(x, n, 0.049 / 36)
    b = upper(x, k, 0.049 / 36) if k else None
    return a, b if k else "-", int(b is not None and max(a, b) < 0.05)


def binomial(good, bad):
    total = good + bad
    return sum(math.comb(total, i) for i in range(good, total + 1)) / (1 << total)


def compare(data):
    means = []
    votes = []
    z = st.NormalDist().inv_cdf(1 - ALPHA)
    for name in (*MARGINS, *VOTES):
        a, b = (data[p, name] for p in BLIND)
        require(len(a) == len(b) == SIZE, "pool count")
        values = a + b
        pos = values.count(1)
        neg = values.count(-1)
        if name in VOTES:
            p = binomial(pos, neg)
            ok = min(sum(a), sum(b)) > 0 and p < ALPHA
            votes.append(
                (
                    name,
                    a.count(1),
                    a.count(-1),
                    b.count(1),
                    b.count(-1),
                    pos,
                    neg,
                    st.fmean(values),
                    p,
                    int(ok),
                )
            )
        else:
            pos = sum(x > 0 for x in values)
            neg = sum(x < 0 for x in values)
            mu = st.fmean(values)
            sd = st.stdev(values)
            se = sd / len(values) ** 0.5
            low = mu - z * se
            margin = MARGINS[name]
            ok = (
                sd > 0
                and pos + neg >= 32
                and min(st.fmean(a), st.fmean(b), low) > margin
            )
            means.append(
                (
                    name,
                    st.fmean(a),
                    st.fmean(b),
                    mu,
                    sd,
                    se,
                    low,
                    margin,
                    pos,
                    neg,
                    int(ok),
                )
            )
    return {
        "means.tsv": render(
            "against a b mean sd se low margin positive negative passed", means
        ),
        "votes.tsv": render(
            "against a_good a_bad b_good b_bad good bad minimum_difference probability passed",
            votes,
        ),
    }


class Review:
    def __init__(self):
        self.samples = defaultdict(list)
        self.cost = defaultdict(Counter)
        self.work = defaultdict(Counter)
        self.quality = defaultdict(Counter)
        self.cues = defaultdict(Counter)
        self.cases = {}

    def score(self, p, i, law, name, changes, scores, keep):
        key = name, LAWS[law]
        row = self.quality[key]
        net = certain = possible = last_harm = 0
        for j, change in enumerate(changes):
            if j not in keep:
                continue
            first, last = scores[j][law]
            net += first.net
            certain += int(last.severity == 1)
            possible += int(last.severity >= 0)
            last_harm += int(4 * last.net <= -last.n)
            h = first.counts
            row.update(
                win_loss=h[6],
                loss_win=h[2],
                win_draw=h[7],
                draw_loss=h[3],
                draw_win=h[5],
                loss_draw=h[1],
            )
            case = (
                p,
                i,
                change.slot,
                *change.job[1:3],
                first.net / 1024,
                last.net / last.n,
                last.n,
                last.severity,
            )
            for kind in ("worst", "certain", "unresolved"):
                if (
                    kind == "certain"
                    and last.severity != 1
                    or kind == "unresolved"
                    and last.severity
                ):
                    continue
                tag = (*key, kind)
                if tag not in self.cases or self.cases[tag][5] > case[5]:
                    self.cases[tag] = case
        row.update(
            pools=1,
            gain=net / 8192,
            switches=len(keep),
            changed=int(bool(keep)),
            certain=certain,
            possible=possible,
            certain_pools=int(certain > 0),
            possible_pools=int(possible > 0),
            last_pools=int(last_harm > 0),
        )
        return net / 8192

    def evaluate(self, p, i, pool, stream):
        cost = self.cost[p,]
        changes = pool.changes
        charge = pool.charge
        history = [policy.History(0, 0, 0)] * 2
        blocks = []
        scores = []
        if changes:
            history = [
                policy.history(stream, l, key, cost)
                for l, key in enumerate(pool.hist[:2])
            ]
            for change in changes:
                block, audit = policy.read(stream, change.job, cost)
                blocks.append(block)
                scores.append(audit)
        bits = tuple(x.cue for x in history)
        cues = policy.assign(bits, pool.hist[2] % 2)
        for law, h in enumerate(history):
            if changes:
                self.cues[p, LAWS[law]].update(
                    active=1,
                    positions=len(changes),
                    short=int(h.moves < 24),
                    unequal=int(history[0].moves != history[1].moves),
                    predicted=h.cue,
                    wrong=int(h.cue != law),
                    swapped=int(pool.hist[2] % 2),
                    different=int(bits[0] != bits[1]),
                    shuffle_wrong=int(cues[law]["shuffle"] != law),
                )
            gains = {}
            retained = {}
            for name in METHODS:
                paid = name in PAID
                start = now()
                decisions = [
                    policy.decide(name, cues[law].get(name), change.keep, blocks[j])
                    for j, change in enumerate(changes)
                ]
                keep = {j for j, x in enumerate(decisions) if x.keep}
                elapsed = now() - start
                work = self.work[p, name, LAWS[law]]
                extra = sum(4096 for x in decisions if x.pairs)
                require(
                    extra == (4096 * len(changes) if paid else 0), "equal block charge"
                )
                work.update(
                    pools=1,
                    moves=charge.moves,
                    partial=charge.partial,
                    pairs=charge.pairs,
                    low_ns=charge.low,
                    high_ns=charge.high,
                    histories=int(paid and bool(changes)),
                    history_moves=h.moves if paid else 0,
                    history_ns=h.ns if paid else 0,
                    extra_steps=extra,
                    extra_pairs=sum(x.pairs for x in decisions),
                    discarded=sum(x.partial for x in decisions),
                    edge_blocks=sum(x.edge for x in decisions),
                    extra_ns=sum(x.ns for x in decisions),
                    decision_ns=elapsed,
                )
                retained[name] = keep
                gains[name] = self.score(p, i, law, name, changes, scores, keep)
            if not law:
                for name in MARGINS:
                    self.samples[p, name].append(gains["cue"] - gains[name])
            else:
                certain = {j for j, x in enumerate(scores) if x[law][1].severity == 1}
                possible = {j for j, x in enumerate(scores) if x[law][1].severity >= 0}
                for name in VOTES:
                    self.samples[p, name].append(
                        policy.vote(retained[name], retained["cue"], certain, possible)
                    )

    def panel(self, path, p, pools):
        with gzip.open(path / f"{p}.txt.gz", "rt", encoding="ascii") as stream:
            for i, pool in enumerate(pools):
                self.evaluate(p, i, pool, stream)
            require(next(stream, None) is None, "extra audit rows")
        for name in METHODS:
            for law in LAWS:
                row = self.work[p, name, law]
                for f in ("visits", "rows", "proposals", "schedule_ns"):
                    row[f] = self.cost[p,][f]
                require(row["pools"] == SIZE, "pool total")
                if name in PAID:
                    control = self.work[p, "uniform", law]
                    require(
                        all(
                            control[f] == row[f]
                            for f in [
                                "visits",
                                "rows",
                                "moves",
                                "history_moves",
                                "extra_steps",
                            ]
                        ),
                        "work mismatch",
                    )

    def results(self, path, create):
        clocks = path / "replay.tsv"
        if create:
            emit(
                clocks,
                table("panel method law", "schedule_ns decision_ns", self.work),
                True,
            )
        with clocks.open() as f:
            require(
                next(f).split()
                == ["panel", "method", "law", "schedule_ns", "decision_ns"],
                "clock header",
            )
            for key, (*fields, s, t) in zip(
                sorted(self.work), csv.reader(f, delimiter="\t"), strict=True
            ):
                require(tuple(fields) == key and min(int(s), int(t)) > 0, "clock order")
                self.work[key]["decision_ns"] = int(t)
                self.work[key]["schedule_ns"] = int(s)
        for row in self.quality.values():
            row["gain"] /= row["pools"]
            row["all_upper"], row["changed_upper"], row["safe"] = limits(row)
        return {
            **compare(self.samples),
            "collection.tsv": table("panel", COMMON + " " + PROBES, self.cost),
            "work.tsv": table("panel method law", WORK, self.work),
            "quality.tsv": table("method law", QUALITY, self.quality),
            "cues.tsv": table(
                "panel law",
                "active positions short unequal predicted wrong swapped different shuffle_wrong",
                self.cues,
            ),
            "cases.tsv": render(
                "method law kind panel pool slot original action first last pairs severity",
                [(*key, *v) for key, v in sorted(self.cases.items())],
            ),
        }


def review(path, work, out, seeds, workers, bundle, received):
    create = bool(work or received)
    require(
        not (work and received)
        and (not seeds or work)
        and (not bundle or work)
        and bool(out) == (create and not bundle),
        "options",
    )
    if not create:
        emit(HERE / "records.sha256", hashes(path, FILES), False)
    salts, weights = front.register(path, work, seeds, bool(received))
    reader = Review()
    if work:
        front.collect(path, work, salts, weights, workers)
    seen = set()
    pools = {
        p: list(front.load(path, salts[p], p, seen, reader.cost[p,], not bundle))
        for p in BLIND
    }
    inputs = front.freeze(path, pools, bool(work))
    if bundle:
        front.export(path, work, inputs, bundle)
        return
    if received:
        front.jobs.receive(path, received)
    elif work:
        front.run(path, work, inputs, workers, False)
    for p in BLIND:
        reader.panel(path, p, pools[p])
    data = reader.results(path, create)
    data.update({n: (path / n).read_text() for n in META})
    data["records.sha256"] = hashes(path, FILES)
    if create:
        out.mkdir(exist_ok=False, parents=True)
    for name, text in data.items():
        emit((out if create else HERE) / name, text, create)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--receive", type=Path)
    args = parser.parse_args()
    review(
        args.records,
        args.collect,
        args.out,
        args.seeds,
        args.workers,
        args.export,
        args.receive,
    )
