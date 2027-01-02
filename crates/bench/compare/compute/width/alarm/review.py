"""Select a single start independently and compare all ten stream statistics."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import records
from audit import check
from build import HERE, hashes
from records import FILES, GAMES, META, PANELS, RULES, emit, formatted, require

METHODS = ("first", "tuned", "mix", "rim")
TARGETS = {"rate": 5000, "first": 50, "tuned": 50, "plain": -500, "other": -500}
COST = "plies opportunities features rim_sets updates standalone_ns"
COUNTS = "games short early by8 by16 late silent alerts"
DEVELOPED = range(2, 8)


def table(header, rows):
    def fmt(x):
        return format(x, ".10g") if isinstance(x, float) else str(x)

    return "".join("\t".join(map(fmt, row)) + "\n" for row in [header.split(), *rows])


def fields(source, header):
    return tuple(source[f] for f in header.split())


def timely(record, k, onset):
    return int(onset < record.alarms[k] <= onset + 16)


def measurements(record, k, c):
    stop = record.alarms[k]
    charges = dict(zip(COST.split(), record.effort(k), strict=True))
    return dict(
        games=1,
        short=int(len(record.steps) < c + 16),
        early=int(0 < stop <= c),
        by8=int(c < stop <= c + 8),
        by16=timely(record, k, c),
        late=int(stop > c + 16),
        silent=int(not stop),
        alerts=int(bool(stop)),
        **charges,
    )


def evidence(counts):
    """Invert the unrounded product for integer sixths on a grid of basis points."""
    require(
        counts and min(counts) >= -6 and max(counts) <= 6 and min(counts.values()) > 0,
        "outcomes",
    )
    boundary = 200 * 120000 ** sum(counts.values())

    def rejects(grid):
        value = math.prod(
            (120000 + 10000 * x - 6 * grid) ** n for x, n in counts.items()
        )
        return value > boundary

    lo, hi = -10000, 10001
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rejects(mid):
            lo = mid
        else:
            hi = mid
    return lo, rejects


def compare(stats):
    rows = []
    for g in GAMES:
        for contrast, margin in TARGETS.items():
            a, b = (stats[p, g, contrast] for p in ("a", "b"))
            require(len(a) == PANELS["a"] and len(b) == PANELS["b"], "panel coverage")
            counts = Counter(a + b)
            low, reject = evidence(counts)
            ok = reject(margin) and all(
                sum(values) * 10000 > 6 * len(values) * margin for values in (a, b)
            )
            direction = -1 if margin < 0 else 1
            estimates = [direction * sum(x) / (6 * len(x)) for x in (a, b, a + b)]
            rows.append(
                (
                    g,
                    contrast,
                    *estimates,
                    "upper" if margin < 0 else "lower",
                    direction * low / 10000,
                    direction * margin / 10000,
                    sum(direction * x > 0 for x in a + b),
                    sum(direction * x < 0 for x in a + b),
                    int(ok),
                )
            )
    return table("game test a b mean side bound margin positive negative passed", rows)


class Report:
    def __init__(self):
        self.physical = defaultdict(Counter)
        self.standalone = defaultdict(Counter)
        self.summary = defaultdict(Counter)
        self.settings = defaultdict(Counter)
        self.tune_work = []
        self.stats = defaultdict(list)
        self.cases = {}

    def group(self, p, game, i, c, rows, seed):
        for k, row in rows.items():
            record = self.physical[p, GAMES[game]]
            sizes = sum(row.sizes)
            individual = [row.effort(j) for j in range(11)]
            record.update(
                games=1,
                plies=len(row.path),
                opportunities=len(row.sizes),
                features=4 * sizes,
                rim_sets=individual[10][3],
                replay_features=sum(e[2] for e in individual),
                standalone_ns=sum(row.clocks),
                updates=sum(e[4] for e in individual),
                elapsed_ns=row.elapsed,
                prepare_ns=row.prepare,
                update_ns=row.update,
            )
            if i % 512 == 0:
                check(game, k, c, row, seed)
        if p == "tune":
            for start in range(9):
                for row in rows.values():
                    self.settings[GAMES[game], start].update(
                        measurements(row, start, c)
                    )

    def read(self, path, salts, p):
        for game, i, c, rows in records.read(path, salts, p):
            seed = records.stream(salts[p], game, i)
            self.group(p, game, i, c, rows, seed)
            yield game, i, c, rows

    def tune(self, path, salts):
        for _ in self.read(path, salts, "tune"):
            pass
        selected = {}
        entries = []
        for g in GAMES:
            selected[g] = max(range(9), key=lambda j: self.settings[g, j]["by16"])
            all_starts = sum((self.settings[g, j] for j in range(9)), Counter())
            winner = self.settings[g, selected[g]]
            for name, cost in (
                ("selected", winner),
                ("all", all_starts),
                ("extra", all_starts - winner),
            ):
                self.tune_work.append((g, name, *fields(cost, "games " + COST)))
            for j in range(9):
                data = self.settings[g, j]
                require(data["games"] == 6 * PANELS["tune"], "tuning sample")
                entries.append(
                    (g, j, *fields(data, COUNTS + " " + COST), int(j == selected[g]))
                )
        return selected, table("game start " + COUNTS + " " + COST + " chosen", entries)

    def blind(self, path, salts, p, chosen):
        for game, i, c, rows in self.read(path, salts, p):
            g = GAMES[game]
            indices = dict(zip(METHODS, (0, chosen[g], 9, 10), strict=True))
            for rule, row in rows.items():
                for method, k in indices.items():
                    entry = measurements(row, k, c)
                    key = g, RULES[rule], method
                    self.summary[key].update(entry)
                    self.standalone[p, *key].update(entry)
                    if method == "mix":
                        kind = None
                        if rule < 2 and entry["alerts"]:
                            kind = "false"
                        elif rule >= 2:
                            if entry["early"]:
                                kind = "early"
                            elif not entry["by16"]:
                                kind = "short" if entry["short"] else "miss"
                        if kind:
                            self.cases.setdefault(
                                (g, RULES[rule], kind),
                                (p, i, c, len(row.path), len(row.steps), row.alarms[9]),
                            )
            hits = {
                m: sum(timely(rows[k], j, c) for k in DEVELOPED)
                for m, j in indices.items()
            }
            self.stats[p, g, "rate"].append(hits["mix"])
            for name in ("first", "tuned"):
                self.stats[p, g, name].append(hits["mix"] - hits[name])
            for j in range(2):
                self.stats[p, g, RULES[j]].append(-6 * int(bool(rows[j].alarms[9])))

    def tables(self):
        checks = []
        for key, row in sorted(self.summary.items()):
            require(
                row["games"]
                == PANELS["a"] + PANELS["b"]
                == sum(row[k] for k in ("early", "by16", "late", "silent")),
                "event counts",
            )
            checks.append(
                (
                    *key,
                    *fields(row, COUNTS),
                    row["by8"] / row["games"],
                    row["by16"] / row["games"],
                    row["alerts"] / row["games"],
                )
            )
        common = "games " + COST + " replay_features elapsed_ns prepare_ns update_ns"
        return {
            "tuning.tsv": table("game scope games " + COST, self.tune_work),
            "quality.tsv": table(
                "game law method " + COUNTS + " rate8 rate16 alarm_rate", checks
            ),
            "tests.tsv": compare(self.stats),
            "collection.tsv": table(
                "panel game " + common,
                [
                    (*key, *fields(row, common))
                    for key, row in sorted(self.physical.items())
                ],
            ),
            "work.tsv": table(
                "panel game law method games " + COST,
                [
                    (*key, row["games"], *fields(row, COST))
                    for key, row in sorted(self.standalone.items())
                ],
            ),
            "cases.tsv": table(
                "game law kind panel stream onset plies opportunities alarm",
                [(*key, *where) for key, where in sorted(self.cases.items())],
            ),
        }


def review(path, work, out, seeds, workers):
    create = bool(work)
    require(create == bool(out) and (not seeds or create), "collection options")
    if not create:
        emit(HERE / "records.sha256", hashes(path, FILES), False)
    salts = records.register(path, work, seeds)
    report = Report()
    if create:
        clocks = {"tune": records.collect(path, work, salts, "tune", workers)}
    selection, chosen = report.tune(path, salts)
    records.lock(path, chosen, create)
    if create:
        for p in ("a", "b"):
            clocks[p] = records.collect(path, work, salts, p, workers)
        emit(path / "clocks.json", formatted(clocks), True)
    clocks = json.loads((path / "clocks.json").read_bytes())
    require(
        set(clocks) == set(PANELS) and min(clocks.values()) > 0, "collection clocks"
    )
    for p in ("a", "b"):
        report.blind(path, salts, p, selection)
    data = report.tables()
    data.update({k: (path / k).read_text() for k in META})
    data["clocks.json"] = formatted(clocks)
    data["records.sha256"] = hashes(path, FILES)
    if create:
        out.mkdir(parents=True, exist_ok=False)
    for name, text in data.items():
        emit((out if create else HERE) / name, text, create)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=Path)
    args = parser.parse_args()
    review(args.records, args.collect, args.out, args.seeds, args.workers)
