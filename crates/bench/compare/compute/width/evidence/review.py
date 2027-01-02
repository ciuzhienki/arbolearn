"""Freeze the index and quotas, charge every check, and rebuild the paired evidence."""

import argparse
import csv
import statistics as st
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns as now

import ledger
from evidence import upper
from jobs import BLIND, emit, hashes, require
from ledger import FILES, HERE, LAWS, META, SIZE
from measure import render
from priority import ALL, CAPS, PRIMARY, QUOTAS, TUNED, demand, freeze, play, train

TOTAL = "roots repeats draw_steps draw_ns visits rows search_ns model_ns solved proposals missing tied verify_pairs verify_steps verify_ns uniform_pairs uniform_moves uniform_ns edge_pairs edge_moves edge_ns interior_pairs interior_moves interior_ns"
WORK = "pools visits rows proposals moves partial interrupted pairs looks switches low_ns high_ns scheduler_ns"
QUALITY = "pools gain switches changed certain possible certain_pools possible_pools win_loss loss_win win_draw draw_loss draw_win loss_draw all_upper changed_upper safe"


def table(keys, fields, data):
    return render(
        keys + " " + fields,
        [(*k, *(row[f] for f in fields.split())) for k, row in sorted(data.items())],
    )


def safety(row):
    """Both denominators count pools with at least one possible severe switch."""
    values = []
    for name in ("pools", "changed"):
        n = row[name]
        values.append(upper(row["possible_pools"], n, 0.049 / 72) if n else None)
    return (
        values[0],
        values[1] if values[1] is not None else "-",
        int(all(x is not None and x < 0.05 for x in values)),
    )


def selected(scores):
    choice = {}
    data = []
    for cap in CAPS:
        for name in TUNED:
            best = max(QUOTAS, key=lambda n: scores[cap, name, n])
            choice[cap, name] = best
            for n in QUOTAS:
                data.append(
                    (cap, name, n, scores[cap, name, n] / SIZE["tune"], int(best == n))
                )
    return choice, render("cap method pairs mean selected", data)


def compare(data):
    rows = []
    z = st.NormalDist().inv_cdf(1 - 0.05 / 16)
    for cap in CAPS:
        for name in PRIMARY:
            a, b = (data[p, cap, name] for p in BLIND)
            require(len(a) == SIZE["a"] and len(b) == SIZE["b"], "sample size")
            values = a + b
            mu = st.fmean(values)
            sd = st.stdev(values)
            se = sd / len(values) ** 0.5
            low = mu - z * se
            high = mu + z * se
            pos = sum(x > 0 for x in values)
            neg = sum(x < 0 for x in values)
            ok = (
                pos + neg >= 32
                and sd > 0
                and min(st.fmean(a), st.fmean(b), low) > 0.0001
            )
            rows.append(
                (
                    cap,
                    name,
                    st.fmean(a),
                    st.fmean(b),
                    mu,
                    sd,
                    se,
                    low,
                    high,
                    pos,
                    neg,
                    int(ok),
                )
            )
    return render("cap against a b mean sd se low high positive negative passed", rows)


class Review:
    def __init__(self):
        self.seen = set()
        self.cost = defaultdict(Counter)
        self.work = defaultdict(Counter)
        self.quality = defaultdict(Counter)
        self.cases = {}
        self.trace = defaultdict(Counter)
        self.overlap = defaultdict(Counter)
        self.samples = defaultdict(list)
        self.rank = {}

    def learn(self, pools):
        data = defaultdict(Counter)
        row = self.work["train", 0, "table", 0]
        for pool in pools:
            start = now()
            for game in pool:
                train(data, game)
            row.update(pools=1, scheduler_ns=now() - start)
        start = now()
        self.rank, table_text = freeze(data)
        row.update(scheduler_ns=now() - start)
        return table_text

    def run(self, p, paths, total, cap, name, quota):
        start = now()
        x = play(paths, name, cap, self.rank, quota)
        elapsed = now() - start
        require(x.moves == min(cap, total), "unequal move charge")
        row = self.work[p, cap, name, quota]
        row.update(
            pools=1,
            moves=x.moves,
            partial=x.partial,
            interrupted=int(x.partial > 0),
            pairs=x.pairs,
            looks=len(x.trace) - int(x.partial > 0),
            switches=x.mask.bit_count(),
            low_ns=x.low,
            high_ns=x.high,
            scheduler_ns=elapsed,
        )
        return x

    def tune(self, pools):
        scores = Counter()
        for pool in pools:
            paths = [(g.gap, g.checks) for g in pool]
            total = demand(paths)
            for cap in CAPS:
                for name in TUNED:
                    for v in QUOTAS:
                        x = self.run("tune", paths, total, cap, name, v)
                        scores[cap, name, v] += (
                            sum(
                                g.audits[0].first.net
                                for i, g in enumerate(pool)
                                if x.mask >> i & 1
                            )
                            / 8192
                        )
        return selected(scores)

    def score(self, p, j, cap, name, mask, pool):
        uniform = 0
        for law, label in enumerate(LAWS):
            key = (cap, name, label)
            row = self.quality[key]
            severe = possible = gain = 0
            for i, g in enumerate(pool):
                if not (mask >> i & 1):
                    continue
                first, last = g.audits[law]
                flag = last.severity
                severe += int(flag == 1)
                possible += int(flag >= 0)
                gain += first.net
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
                    j,
                    i,
                    g.base,
                    g.move,
                    first.net / 1024,
                    last.net / last.n,
                    last.n,
                    flag,
                )
                worst = (*key, "worst")
                if worst not in self.cases or case[5] < self.cases[worst][5]:
                    self.cases[worst] = case
                if flag >= 0:
                    self.cases.setdefault((*key, "possible"), case)
            row.update(
                pools=1,
                gain=gain / 8192,
                switches=mask.bit_count(),
                changed=int(bool(mask)),
                certain=severe,
                possible=possible,
                certain_pools=int(severe > 0),
                possible_pools=int(possible > 0),
            )
            if law == 0:
                uniform = gain / 8192
        return uniform

    def blind(self, p, pools, choice):
        for j, pool in enumerate(pools):
            paths = [(g.gap, g.checks) for g in pool]
            total = demand(paths)
            for cap in CAPS:
                samples = {}
                for name in ALL:
                    x = self.run(p, paths, total, cap, name, choice.get((cap, name), 0))
                    gain = self.score(p, j, cap, name, x.mask, pool)
                    samples[name] = (
                        tuple((i, k) for i, k, *_ in x.trace),
                        x.mask,
                        gain,
                    )
                    if name == "evidence":
                        previous = None
                        for i, k, b, rival, hit in x.trace:
                            self.trace[cap, k, b].update(
                                started=1,
                                competing=rival,
                                continued=int(previous == i),
                                complete=int(hit >= 0),
                                accepted=int(hit == 1),
                            )
                            previous = i
                for a, b in combinations(ALL, 2):
                    left, right = samples[a], samples[b]
                    self.overlap[p, cap, a, b].update(
                        pools=1,
                        checks=int(left[0] != right[0]),
                        actions=int(left[1] != right[1]),
                        gains=int(left[2] != right[2]),
                    )
                for name in PRIMARY:
                    self.samples[p, cap, name].append(
                        samples["evidence"][2] - samples[name][2]
                    )

    def clocks(self, path, create):
        for (p, *_), row in self.work.items():
            src = self.cost[p,]
            require(row["pools"] == SIZE[p], "missing pools")
            for k in ("visits", "rows", "proposals"):
                row[k] = src[k]
            if p == "train":
                row.update(
                    moves=src["verify_steps"],
                    pairs=src["verify_pairs"],
                    low_ns=src["verify_ns"],
                    high_ns=src["verify_ns"],
                    looks=5 * src["proposals"],
                )
        file = path / "replay.tsv"
        header = "panel cap method quota"
        if create:
            emit(file, table(header, "scheduler_ns", self.work), True)
        seen = set()
        with file.open() as f:
            require(
                next(f).split() == (header + " scheduler_ns").split(), "clock header"
            )
            for panel, cap, name, q, t in csv.reader(f, delimiter="\t"):
                key = panel, int(cap), name, int(q)
                require(key in self.work and key not in seen and int(t) >= 0, "clock")
                self.work[key]["scheduler_ns"] = int(t)
                seen.add(key)
        require(seen == self.work.keys(), "clock keys")

    def results(self):
        require(len(self.quality) == 36, "risk rows")
        for row in self.quality.values():
            row["gain"] /= row["pools"]
            row["all_upper"], row["changed_upper"], row["safe"] = safety(row)
        return {
            "collection.tsv": table("panel", TOTAL, self.cost),
            "work.tsv": table("panel cap method quota", WORK, self.work),
            "quality.tsv": table("cap method law", QUALITY, self.quality),
            "paired.tsv": compare(self.samples),
            "cases.tsv": render(
                "cap method law example panel pool slot original action first last pairs severity",
                [(*k, *case) for k, case in sorted(self.cases.items())],
            ),
            "bins.tsv": table(
                "cap stage bin",
                "started competing continued complete accepted",
                self.trace,
            ),
            "overlap.tsv": table(
                "panel cap first second", "pools checks actions gains", self.overlap
            ),
        }


def review(path, work, out, seeds, workers):
    create = bool(work)
    require(create == bool(out) and (not seeds or create), "collection options")
    if not create:
        emit(HERE / "records.sha256", hashes(path, FILES), False)
    salts, weights = ledger.register(path, work, seeds)
    reader = Review()

    def records(p):
        if work:
            ledger.collect(path, work, weights, salts, p, workers)
        return ledger.load(path, salts, p, reader.seen, reader.cost[p,])

    index = reader.learn(records("train"))
    choice, selection = reader.tune(records("tune"))
    ledger.lock(path, index, selection, create)
    for p in BLIND:
        if work:
            ledger.collect(path, work, weights, salts, p, workers)
    for p in BLIND:
        reader.blind(
            p, ledger.load(path, salts, p, reader.seen, reader.cost[p,]), choice
        )
    reader.clocks(path, create)
    data = reader.results()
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
    options = parser.parse_args()
    review(
        options.records, options.collect, options.out, options.seeds, options.workers
    )
