# usage: review.py --records DIR [--out DIR] [--repeat TSV.GZ]
"""Audit move payoffs, measured work, and balanced timing contrasts."""

import argparse
import gzip
import math
import statistics as st
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import design
from design import FAMILY, HERE, METHODS, PAIRS, PANELS, blocks, records
from endgame.review import costs_under, count_changes, table
from evidence import upper
from inference import holm, paired
from plan import digest, require
from registration import emit

Z = st.NormalDist().inv_cdf(1 - 0.025 / FAMILY)


def variance(values, lag):
    n = len(values)
    center = st.fmean(values)
    x = [v - center for v in values]
    total = math.fsum(v * v for v in x)
    for h in range(1, min(n, lag + 1)):
        total += (
            2
            * (1 - h / (lag + 1))
            * math.fsum(a * b for a, b in zip(x[h:], x[:-h], strict=True))
        )
    return total * n / (n - 1)


def clocks(parts):
    x, y = (sum(p[k] for part in parts for p in part) for k in (0, 1))
    ratio = x / y
    errors = [[a - ratio * b for a, b in part] for part in parts]
    result = {"ratio": ratio}
    fast = True
    for label, part in zip(PANELS, parts, strict=True):
        r = sum(a for a, _ in part) / sum(b for _, b in part)
        result[label] = r
        fast &= r < 1
    for lag in (0, 4, 16):
        var = sum(variance(part, lag) for part in errors)
        half = Z * math.sqrt(max(0, var)) / x
        result[f"lo{lag}"] = ratio * math.exp(-half)
        result[f"hi{lag}"] = ratio * math.exp(half)
        fast &= var > 0 and result[f"hi{lag}"] < 1
    result["faster"] = int(fast)
    return result


def readout(row, arm, truth, task):
    tag, code, stop, *values = row.split()
    v, r, p, a, search, choice, total = map(int, values)
    require(tag == "D" and code == str(arm) and a in truth, "action or order")
    b = 32 if arm < 4 else 64
    limit = b if arm % 2 == 0 else 15 * b // 16
    require(
        (stop == "S" and 0 < v <= limit and truth[a] == max(truth.values()))
        or (v == limit and stop == ("B" if arm % 4 < 2 else "P")),
        "stop or proof",
    )
    bound = 9 if task == "hex" else 2 * int(task) + 2
    require(
        1 <= r <= v + 1 and r <= p <= r * bound and 0 < search <= choice <= total,
        "cost or clock",
    )
    return a, {
        "visits": v,
        "rows": r,
        "plies": p,
        "search_ns": search,
        "choice_ns": choice,
        "total_ns": total,
        "solved": int(stop == "S"),
    }


def compile_checkers(tmp):
    programs = {}
    for game, source in [
        ("hex", HERE / "hex_check.rs"),
        ("othello", records.HERE / "oracle.rs"),
    ]:
        programs[game] = tmp / game
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "-O",
                "-Dwarnings",
                source,
                "-o",
                programs[game],
            ],
            check=True,
        )
    return programs


class Study:
    def __init__(self):
        self.matrix = defaultdict(Counter)
        self.groups = defaultdict(Counter)
        self.pairs = defaultdict(Counter)
        self.samples = defaultdict(list)
        self.clocks = defaultdict(list)
        self.cases = {}
        self.seen = set()

    def play(self, lines, panel, task, job, count, queries, expect):
        tag, key, line, seed, leaf, order, path, own, opp, draw, solve, labels = next(
            lines
        ).split()
        require(
            tag == "R" and (key, int(line), int(seed), int(leaf), order) == job, "job"
        )
        own, opp = int(own, 16), int(opp, 16)
        truth = dict(tuple(map(int, pair.split(":"))) for pair in labels.split(","))
        require(len(truth) >= 2 and min(int(draw), int(solve)) >= 0, "root")
        require(
            task == "hex" or (own | opp).bit_count() == 64 - int(task), "empty count"
        )
        queries.append(f"{count}\t{path}\n")
        expect.append((count, own, opp, len(path.split(",")), labels))
        board = task, own, opp
        self.groups[task, panel].update(
            roots=1,
            legal=len(truth),
            distinct_values=int(len(set(truth.values())) > 1),
            repeats=int(board in self.seen),
            draw_ns=int(draw),
            solve_ns=int(solve),
        )
        self.seen.add(board)
        answers = {}
        for arm in map(int, order):
            a, cost = readout(next(lines), arm, truth, task)
            b, name = 32 if arm < 4 else 64, METHODS[arm % 4]
            answers[b, name] = (a, truth[a], cost["total_ns"])
            best = max(truth.values())
            self.matrix[task, b, name, panel].update(
                roots=1,
                utility=truth[a],
                loss=best - truth[a],
                hits=int(truth[a] == best),
                **cost,
            )
        return answers

    def add(self, panel, task, index, answers):
        for b in (32, 64):
            for candidate, control in PAIRS:
                key = (task, b, candidate, control)
                x = [g[b, candidate] for g in answers]
                y = [g[b, control] for g in answers]
                changes = [a[1] - c[1] for a, c in zip(x, y, strict=True)]
                self.samples[*key, panel].append(st.fmean(changes))
                self.clocks[*key, panel].append(
                    (sum(a[2] for a in x), sum(a[2] for a in y))
                )
                row = self.pairs[key]
                if -min(changes) > row["worst_drop"]:
                    i = changes.index(min(changes))
                    self.cases[key] = {
                        "panel": panel,
                        "pool": index,
                        "slot": i,
                        "before": y[i][0],
                        "after": x[i][0],
                        "old": y[i][1],
                        "new": x[i][1],
                    }
                row["changed"] += sum(a[0] != c[0] for a, c in zip(x, y, strict=True))
                count_changes(row, changes)

    def inspect(self, path, salts, programs):
        deferred = defaultdict(lambda: ([], []))
        with gzip.open(path, "rt", encoding="ascii") as f:
            for p, t, i, jobs in blocks(salts):
                queries, expect = deferred[p, t]
                games = [
                    self.play(f, p, t, row, len(queries), queries, expect)
                    for row in jobs
                ]
                self.add(p, t, i, games)
            require(next(f, None) is None, "extra record")
        for (_, task), (queries, expect) in deferred.items():
            records.verify(
                programs["hex" if task == "hex" else "othello"], queries, expect
            )

    def report(self):
        require(len(self.pairs) == FAMILY, "family")
        tests = {
            k: paired(self.samples[*k, "a"] + self.samples[*k, "b"]) for k in self.pairs
        }
        adjusted = holm({k: test.p for k, test in tests.items()})
        timing = {}
        pairs = {}
        for key, counts in self.pairs.items():
            pairs[key] = row = dict(counts)
            task, b, cand, ctrl = key
            x, y = (
                [self.matrix[task, b, name, p] for p in PANELS] for name in (cand, ctrl)
            )
            test = tests[key]
            a, c = (self.samples[*key, p] for p in PANELS)
            n = len(a) + len(c)
            row.update(
                gain_a=st.fmean(a),
                gain_b=st.fmean(c),
                gain=test.mean,
                lo=test.lo,
                hi=test.hi,
                p=test.p,
                holm=adjusted[key],
                risk_upper=upper(row["bad_pools"], n, 0.05 / FAMILY),
                lost_rate=row["win_to_loss"] / (n * 8),
                saved_rate=row["loss_to_win"] / (n * 8),
            )
            timing[key] = clock = clocks([self.clocks[*key, p] for p in PANELS])
            cost = [costs_under(m, r) for m, r in zip(x, y, strict=True)]
            gain = adjusted[key] < 0.05 and min(row["gain_a"], row["gain_b"]) > 0
            safe = row["risk_upper"] < 0.05
            saved = [1 - m["visits"] / r["visits"] for m, r in zip(x, y, strict=True)]
            replace = bool(
                gain and safe and all(cost) and min(saved) > 0 and clock["faster"]
            )
            row.update(
                gain_ok=int(gain),
                risk_ok=int(safe),
                work_a=int(cost[0]),
                work_b=int(cost[1]),
                save_a=saved[0],
                save_b=saved[1],
                replace=int(replace) if (cand, ctrl) == ("trim", "native") else "-",
            )
        for row in self.matrix.values():
            row["mean"] = row["utility"] / row["roots"]
            row["regret"] = row["loss"] / row["roots"]
            row["optimal"] = row["hits"] / row["roots"]
        keys = "task B candidate control"
        return {
            "groups.tsv": table(
                "task panel",
                "roots legal distinct_values repeats draw_ns solve_ns",
                self.groups,
            ),
            "matrix.tsv": table(
                "task B method panel",
                "roots mean regret optimal solved visits rows plies search_ns choice_ns total_ns",
                self.matrix,
            ),
            "paired.tsv": table(
                keys,
                "gain_a gain_b gain lo hi p holm changed better tied worse worst_drop win_to_loss loss_to_win lost_rate saved_rate bad_pools good_pools risk_upper gain_ok risk_ok work_a work_b save_a save_b replace",
                pairs,
            ),
            "timing.tsv": table(
                keys, "a b ratio lo4 hi4 lo0 hi0 lo16 hi16 faster", timing
            ),
            "cases.tsv": table(
                keys, "panel pool slot before after old new", self.cases
            ),
        }


def normalized(row):
    cells = row.split(b"\t")
    if cells[0] == b"R":
        del cells[9:11]
    else:
        del cells[7:]
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repeat", type=Path)
    a = parser.parse_args()
    salts = design.check(a.records)
    path = a.records / "schedule.tsv.gz"
    if a.repeat:
        require(not path.samefile(a.repeat), "same archive")
        with gzip.open(path) as left, gzip.open(a.repeat) as right:
            for i, (x, y) in enumerate(zip(left, right, strict=True), 1):
                require(normalized(x) == normalized(y), f"changed record {i}")
    study = Study()
    with tempfile.TemporaryDirectory() as tmp:
        study.inspect(path, salts, compile_checkers(Path(tmp)))
    report = study.report()
    for name in ("registration.json", "seeds.json"):
        report[name] = (a.records / name).read_text()
    report["records.sha256"] = "".join(
        f"{digest((a.records / name).read_bytes())}  {name}\n"
        for name in ("registration.json", "schedule.tsv.gz", "seeds.json")
    )
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    for name, text in report.items():
        emit((a.out or HERE) / name, text, bool(a.out))
    print("Checked", sum(row["roots"] for row in study.groups.values()), "games")


if __name__ == "__main__":
    main()
