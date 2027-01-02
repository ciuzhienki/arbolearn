"""Freeze the serial comparator before opening either blind panel."""

import argparse
import csv
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns as now

import stage
from evidence import upper
from jobs import BLIND, FILES, META, emit, hashes, lock, receive, require
from measure import render
from scheduler import ALL, CAPS, SERIAL, SIDE, inspect, load, play
from stage import HERE, SIZE

WORK = "roots visits rows solved search_ns model_ns rival_ns proposals switched steps partial looks pairs low_ns high_ns replay_ns"
QUALITY = "pools mean switches changed_pools certain possible certain_pools possible_pools win_loss loss_win win_draw draw_loss draw_win loss_draw low high ok"
TOTAL = "roots repeats draw_steps draw_ns searches visits rows search_ns model_ns rival_ns missing tied duplicate verify_pairs verify_steps verify_ns uniform_pairs uniform_steps uniform_ns"
DIAG = (
    "pools active competing binding competing_binding different_choices different_gains"
)


def table(keys, header, rows):
    return render(
        keys + " " + header,
        [
            (*k, *(row.get(x, 0) for x in header.split()))
            for k, row in sorted(rows.items())
        ],
    )


def calibrated(training):
    best = {}
    data = []
    for cap in CAPS:

        def gain(p, name, cap=cap):
            return training[p, cap, name] / SIZE[p]

        chosen = sorted(SERIAL, key=lambda n: -gain("dev", n))[:2]
        best[cap] = max(
            (n for n in SERIAL if n in chosen), key=lambda n: gain("validation", n)
        )
        for n in SERIAL:
            data.append(
                (
                    cap,
                    n,
                    gain("dev", n),
                    int(n in chosen),
                    gain("validation", n),
                    int(n == best[cap]),
                )
            )
    return best, render("cap method dev finalist validation selected", data)


def safety(row):
    bounds = [
        upper(row["possible_pools"], n, 0.049 / 24) if n else None
        for n in (row["pools"], row["changed_pools"])
    ]
    return (
        bounds[0],
        bounds[1] if bounds[1] is not None else "-",
        int(all(v is not None and v < 0.05 for v in bounds)),
    )


def contrasts(pool, best):
    low, high = CAPS
    x = pool[low, "gap"] - pool[low, "round"]
    y = pool[high, "round"] - pool[high, "gap"]
    ctrl = (
        pool[low, "gap"]
        - pool[low, best[low]]
        + pool[high, "round"]
        - pool[high, best[high]]
    ) / 2
    return (x, y, x + y, ctrl)


class Review:
    def __init__(self):
        self.seen = set()
        self.total = defaultdict(Counter)
        self.work = defaultdict(Counter)
        self.scores = defaultdict(Counter)
        self.training = Counter()
        self.samples = defaultdict(list)
        self.cases = {}
        self.choices = defaultdict(Counter)

    def score(self, key, panel, index, games, mask):
        row = self.scores[key]
        certain = possible = False
        gain = 0
        for i, game in enumerate(games):
            if not mask & (1 << i):
                continue
            first, last = game.audit[0], game.audit[-1]
            gain += first.net
            h = first.counts
            flag = last.severity
            certain |= flag == 1
            possible |= flag >= 0
            row.update(
                certain=int(flag == 1),
                possible=int(flag >= 0),
                win_loss=h[6],
                loss_win=h[2],
                win_draw=h[7],
                draw_loss=h[3],
                draw_win=h[5],
                loss_draw=h[1],
            )
            if key not in self.cases or first.net < self.cases[key][0]:
                self.cases[key] = (
                    first.net,
                    panel,
                    index,
                    i,
                    game.original,
                    game.action,
                    first.net / first.n,
                    last.net / last.n,
                    last.n,
                    flag,
                )
        mean = gain / 8192
        row.update(
            pools=1,
            mean=mean,
            switches=mask.bit_count(),
            changed_pools=int(bool(mask)),
            certain_pools=int(certain),
            possible_pools=int(possible),
        )
        return mean

    def run(self, key, panel, index, games, base, demand):
        cap, name = key
        method = "gap" if name in SIDE else name
        start = now()
        result = play(games, method, cap)
        elapsed = now() - start
        active = sum(bool(t.checks) for t in games)
        require(
            result.steps == min(demand, cap), "step identity including partial work"
        )
        dst = self.work[panel, cap, name]
        dst.update(base)
        dst.update(
            roots=8,
            proposals=active,
            switched=result.mask.bit_count(),
            steps=result.steps,
            partial=result.partial,
            pairs=result.pairs,
            looks=result.looks,
            low_ns=result.low,
            high_ns=result.high,
            replay_ns=elapsed,
        )
        cost = base["visits"], base["rows"], result.steps
        if panel in BLIND:
            value = self.score(key, panel, index, games, result.mask)
        else:
            value = (
                sum(
                    t.audit[0].net
                    for i, t in enumerate(games)
                    if result.mask & (1 << i)
                )
                / 8192
            )
            self.training[panel, cap, name] += value
        return value, result.mask, cost

    def process(self, path, salts, p, best=None):
        for i, tracks, direct, full, rival in load(
            path, salts[p], p, self.seen, self.total[p,]
        ):
            demand = sum(map(inspect, tracks))
            other = sum(map(inspect, direct))
            active = sum(bool(t.checks) for t in tracks)
            pool = {}
            for cap in CAPS:
                costs = set()
                masks = {}
                for name in ALL if best else SERIAL:
                    key = cap, name
                    value, mask, cost = self.run(key, p, i, tracks, full, demand)
                    pool[key] = value
                    costs.add(cost)
                    masks[name] = mask
                require(len(costs) == 1, "unequal paid work")
                if best:
                    self.choices[p, cap].update(
                        pools=1,
                        active=int(active > 0),
                        competing=int(active >= 2),
                        binding=int(demand > cap),
                        competing_binding=int(active >= 2 and demand > cap),
                        different_choices=int(masks["gap"] != masks["round"]),
                        different_gains=int(pool[cap, "gap"] != pool[cap, "round"]),
                    )
                    if direct:
                        self.run((cap, "subset"), p, i, tracks, full, demand)
                        self.run((cap, "rival"), p, i, direct, rival, other)
            if best:
                self.samples[p].append(contrasts(pool, best))

    def clocks(self, path, create):
        name = path / "replay.tsv"
        if create:
            emit(name, table("panel cap method", "replay_ns", self.work), True)
        seen = set()
        with name.open() as stream:
            require(
                next(stream).split() == ["panel", "cap", "method", "replay_ns"],
                "timing header",
            )
            for p, c, n, t in csv.reader(stream, delimiter="\t"):
                k = p, int(c), n
                require(k in self.work and k not in seen and int(t) >= 0, "time")
                self.work[k]["replay_ns"] = int(t)
                seen.add(k)
        require(seen == self.work.keys(), "timing rows")

    def compare(self):
        z = st.NormalDist().inv_cdf(1 - 0.05 / 8)
        rows = []
        for i, label in enumerate(("gap", "round", "interaction", "tuned")):
            a, b = ([v[i] for v in self.samples[p]] for p in BLIND)
            values = a + b
            require(len(a) == SIZE["a"] and len(b) == SIZE["b"], "panel count")
            mean = st.fmean(values)
            sd = st.stdev(values)
            n = sum(x != 0 for x in values)
            se = sd / len(values) ** 0.5
            lo = mean - z * se
            ok = int(n >= 32 and sd > 0 and min(st.fmean(a), st.fmean(b), lo) > 0)
            rows.append(
                (
                    label,
                    st.fmean(a),
                    st.fmean(b),
                    mean,
                    sd,
                    se,
                    lo,
                    mean + z * se,
                    n,
                    ok,
                )
            )
        return render("contrast a b mean sd se low high unequal passed", rows)

    def results(self):
        require(len(self.scores) == 12, "risk count")
        for v in self.scores.values():
            v["mean"] /= v["pools"]
            v["low"], v["high"], v["ok"] = safety(v)
        rows = [(*k, *v[1:]) for k, v in sorted(self.cases.items())]
        return {
            "work.tsv": table("panel cap method", WORK, self.work),
            "collection.tsv": table("panel", TOTAL, self.total),
            "quality.tsv": table("cap method", QUALITY, self.scores),
            "opportunity.tsv": table("panel cap", DIAG, self.choices),
            "paired.tsv": self.compare(),
            "cases.tsv": render(
                "cap method panel pool slot original action first last count severity",
                rows,
            ),
        }


def review(path, work, out, seeds, workers, bundle, folder):
    create = bool(work or folder)
    require(
        not (work and folder) and (not seeds or work) and (not bundle or work),
        "arguments",
    )
    require(not create or out is not None, "missing output")
    if not create:
        emit(HERE / "records.sha256", hashes(path, FILES), False)
    salts, weights = stage.register(path, work, seeds, bool(folder))
    study = Review()
    for p in ("dev", "validation"):
        if work:
            stage.collect(path, work, weights, salts, p, workers)
        study.process(path, salts, p)
    best, text = calibrated(study.training)
    lock(path, text, bool(work))
    if bundle:
        stage.export(path, work, weights, salts, bundle)
        return
    if folder:
        receive(path, folder)
    if work:
        for p in BLIND:
            stage.collect(path, work, weights, salts, p, workers)
    for p in BLIND:
        study.process(path, salts, p, best)
    study.clocks(path, create)
    result = study.results()
    result.update({m: (path / m).read_text() for m in META})
    result["records.sha256"] = hashes(path, FILES)
    if create:
        out.mkdir(parents=True, exist_ok=False)
    for name, data in result.items():
        emit((out if create else HERE) / name, data, create)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--workers", type=int, default=1)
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
