"""Collect or verify all decisions and reproduce the registered comparisons."""

import argparse
import gzip
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import frozen
from endgame.review import costs_under, count_changes, table
from evidence import upper
from frozen import (
    BLIND,
    FILES,
    HERE,
    META,
    SIZES,
    TASKS,
    digest,
    emit,
    records,
    require,
)
from inference import holm, paired
from registration import freeze
from schedule.review import compile_checkers

FIXED = ("native", "middle", "long")
ARMS = (*FIXED, "guard")
PAIRS = tuple(("guard", x) for x in ("native", "long", "tuned", "shift", "zero")) + (
    ("long", "native"),
)
FAMILY = len(TASKS) * len(PAIRS)


@dataclass(frozen=True)
class Decision:
    plan: int
    action: int
    score: int
    solved: bool
    lo: int
    hi: int
    visits: int
    rows: int
    plies: int
    counts: dict
    shortlist: set
    trace: str = ""
    probe_ns: int = 0
    ns: int = 0

    @property
    def cert(self):
        return self.lo == 1

    def ordinary(self):
        return replace(self, trace="", probe_ns=0, ns=0)


def forecast(m, trace):
    if m == 2:
        require(not trace, "no cut")
        return 64
    k = (3 * m + 3) // 4
    for i, c in enumerate(trace):
        require(c in "WDLT" and i < m, "probe")
        w = trace[: i + 1].count("W")
        if c == "T" or w >= k or w + m - i - 1 < k:
            require(i + 1 == len(trace), "late probe")
            return 96 if w >= k else 64
    raise ValueError("unfinished probe")


def decision(line, arm, truth, task, prior=None):
    tag, code, plan, cap, stop, v, r, p, a, lo, hi, trace, cached, probe, ns, *edges = (
        line.split()
    )
    plan, cap, v, r, p, a, lo, hi, cached, probe, ns = map(
        int, (plan, cap, v, r, p, a, lo, hi, cached, probe, ns)
    )
    trace = "" if trace == "-" else trace
    require(tag == "D" and int(code) == arm and a in truth, "arm or action")
    require(
        cap == (96 if prior else 64) and 0 <= probe <= ns and ns > 0,
        "checkpoint or clock",
    )
    if arm == 3:
        require(plan == forecast(len(truth), trace), "branch")
        require(cached == len(trace.rstrip("T")) and cached < r, "cache")
        require(task != "hex" or "D" not in trace, "Hex draw")
    else:
        require(
            not trace and cached == probe == 0 and plan == (64, 80, 96)[arm],
            "fixed arm",
        )
    solved = stop == "S"
    require(
        (solved and 0 < v <= cap and truth[a] == max(truth.values()))
        or (v == cap and stop == ("B" if cap == plan else "P")),
        "proof or stop",
    )
    require(-1 <= lo <= truth[a] <= hi <= 1 and (lo < 1 or solved), "bounds")
    limit = 9 if task == "hex" else 20
    require(1 <= r <= v + 1 and r <= p <= r * limit, "work")
    counts, survivors = {}, set()
    for i, (move, raw) in enumerate(zip(truth, edges, strict=True)):
        action, count, live = map(int, raw.split(":"))
        require(
            move == action and live in (0, 1) and count >= int(i < len(trace)), "edge"
        )
        counts[move] = count
        if live:
            survivors.add(move)
    require(sum(counts.values()) == v and counts[a] > 0, "visits")
    if prior:
        dr, dp = r - prior.rows, p - prior.plies
        require(
            arm == 2
            and not prior.solved
            and prior.visits < v
            and 0 <= dr <= v - prior.visits
            and dr <= dp <= dr * limit
            and all(counts[m] >= prior.counts[m] for m in truth),
            "continuation",
        )
        ns += prior.ns
    return Decision(
        plan, a, truth[a], solved, lo, hi, v, r, p, counts, survivors, trace, probe, ns
    )


def shift(key, games):
    by_width = defaultdict(list)
    for i, g in enumerate(games):
        guard = g["guard"]
        width = len(guard.counts)
        if width > 2 and not guard.trace.endswith("T"):
            by_width[width].append(i)
    mapping = list(range(len(games)))
    for width, ids in by_width.items():
        if len(ids) > 1:
            offset = 1 + int(digest(f"{key}:shift:{width}".encode()), 16) % (
                len(ids) - 1
            )
            for i, idx in enumerate(ids):
                mapping[idx] = ids[(i + offset) % len(ids)]
    for g, j in zip(games, mapping, strict=True):
        branch = games[j]["guard"].plan
        chosen = g["native" if branch == 64 else "long"]
        trace = g["guard"].trace
        require(
            chosen.rows > len(trace.rstrip("T"))
            and all(list(chosen.counts.values())[: len(trace)]),
            "shift cache",
        )
        g["shift"] = replace(chosen, trace=trace, ns=0)
    return sum(i == j for i, j in enumerate(mapping))


def select(matrix):
    choices, lines = {}, {}
    for task in TASKS:

        def rank(panel, task=task):
            return sorted(FIXED, key=lambda name: -matrix[task, name, panel]["utility"])

        finalists = rank("dev")[:2]
        winner = next(m for m in rank("validation") if m in finalists)
        choices[task] = winner
        for m in FIXED:
            dev, val = (matrix[task, m, p] for p in ("dev", "validation"))
            lines[task, m] = {
                "dev": dev["utility"] / dev["roots"],
                "finalist": int(m in finalists),
                "validation": val["utility"] / val["roots"],
                "selected": int(winner == m),
            }
    return choices, table("task method", "dev finalist validation selected", lines)


class Study:
    def __init__(self):
        self.matrix = defaultdict(Counter)
        self.groups = defaultdict(Counter)
        self.pairs = defaultdict(Counter)
        self.losses = defaultdict(Counter)
        self.samples = defaultdict(list)
        self.cases = {}
        self.seen = set()
        self.chosen = {}

    def game(self, stream, panel, job, queries, expected):
        tag, task, line, search, leaf, order, path, own, opp, draw, solve, labels = (
            next(stream).split()
        )
        require(
            tag == "R" and (task, int(line), int(search), int(leaf), order) == job,
            "job",
        )
        own, opp = int(own, 16), int(opp, 16)
        truth = dict(tuple(map(int, p.split(":"))) for p in labels.split(","))
        require(len(truth) >= 2 and min(int(draw), int(solve)) >= 0, "root")
        require((own | opp).bit_count() == (16 if task == "hex" else 55), "stones")
        index = len(queries)
        queries.append(f"{index}\t{path}\n")
        expected.append((index, own, opp, len(path.split(",")), labels))
        code = (task, own, opp)
        self.groups[task, panel].update(
            roots=1,
            legal=len(truth),
            mixed=int(len(set(truth.values())) > 1),
            repeats=int(code in self.seen),
            draw_ns=int(draw),
            solve_ns=int(solve),
        )
        self.seen.add(code)
        first = min(truth)
        answers = {
            "zero": Decision(0, first, truth[first], False, -1, 1, 0, 0, 0, {}, set())
        }
        for arm in map(int, order):
            d = decision(next(stream), arm, truth, task)
            answers[ARMS[arm]] = d
            if arm == 2:
                answers["full"] = (
                    d if d.solved else decision(next(stream), arm, truth, task, d)
                )
        guard = answers["guard"]
        control = answers["native" if guard.plan == 64 else "long"]
        require(guard.ordinary() == control.ordinary(), "inconsistent cache replay")
        if panel in BLIND:
            answers["tuned"] = answers[self.chosen[task]]
        return max(truth.values()), answers

    def scan(self, path, panel, salt, programs):
        checks = defaultdict(lambda: ([], []))
        with gzip.open(path / f"{panel}.tsv.gz", "rt", encoding="ascii") as stream:
            for task, index, key, jobs in frozen.blocks(panel, salt):
                games = [self.game(stream, panel, job, *checks[task]) for job in jobs]
                pool = [g for _, g in games]
                if panel in BLIND:
                    group = self.groups[task, panel]
                    group["unpaired"] += shift(key, pool)
                    group["same_plan"] += sum(
                        g["guard"].plan == g["shift"].plan for g in pool
                    )
                    self.compare(task, panel, index, pool)
                for best, game in games:
                    for name, d in game.items():
                        self.matrix[task, name, panel].update(
                            roots=1,
                            utility=d.score,
                            loss=best - d.score,
                            hits=int(d.score == best),
                            solved=int(d.solved),
                            solved_wins=int(d.solved and d.score == 1),
                            cert=int(d.cert),
                            visits=d.visits,
                            rows=d.rows,
                            plies=d.plies,
                            probes=len(d.trace),
                            prefetched=len(d.trace.rstrip("T")),
                            terminals=int(d.trace.endswith("T")),
                            long=int(d.plan == 96),
                            probe_ns=d.probe_ns,
                            ns=d.ns,
                        )
            require(next(stream, None) is None, "extra record")
        for task, args in checks.items():
            records.verify(programs["hex" if task == "hex" else "othello"], *args)

    def compare(self, task, panel, index, pool):
        for game in pool:
            old, new, full = (game[n] for n in ("native", "long", "full"))
            if old.cert and not new.cert:
                a = old.action
                key = task, int(a in new.shortlist), int(new.counts[a] < old.counts[a])
                self.losses[key].update(
                    lost=1,
                    native_visits=old.counts[a],
                    long_visits=new.counts[a],
                    guard_kept=int(game["guard"].cert),
                    changed=int(new.action != a),
                    win_to_loss=int(new.score == -1),
                    win_to_draw=int(new.score == 0),
                    extra_visits=full.visits - new.visits,
                    extra_rows=full.rows - new.rows,
                    extra_plies=full.plies - new.plies,
                    recovered=int(full.cert),
                    same_move=int(full.cert and a == full.action),
                    final_loss=int(full.score == -1),
                )
        for candidate, control in PAIRS:
            key = task, candidate, control
            row = self.pairs[key]
            changes, proofs, residual = [], [], False
            for i, game in enumerate(pool):
                x, y = game[candidate], game[control]
                delta = x.score - y.score
                changes.append(delta)
                proofs.append(int(x.cert) - int(y.cert))
                residual |= delta == -2 and not y.cert
                row.update(
                    changed=int(x.action != y.action),
                    lost=int(y.cert and not x.cert),
                    new=int(x.cert and not y.cert),
                    certified_decline=int(y.cert and delta < 0),
                    other_decline=int(not y.cert and delta < 0),
                    certified_flip=int(delta == -2 and y.cert),
                    other_flip=int(delta == -2 and not y.cert),
                    win_to_draw=int(y.score == 1 and x.score == 0),
                    draw_to_loss=int(y.score == 0 and x.score == -1),
                )
                if delta < 0:
                    case = {
                        "panel": panel,
                        "pool": index,
                        "slot": i,
                        "before": y.action,
                        "after": x.action,
                        "old": y.score,
                        "new": x.score,
                        "certified": int(y.cert),
                        "prior_visits": y.visits,
                        "plan": x.plan,
                        "guard_trace": game["guard"].trace or "-",
                    }
                    worst = self.cases.get((*key, "worst"))
                    if not worst or delta < worst["new"] - worst["old"]:
                        self.cases[*key, "worst"] = case
                    if y.cert:
                        self.cases.setdefault((*key, "certified"), case)
            row["residual"] += int(residual)
            count_changes(row, changes)
            for metric, deltas in (("payoff", changes), ("certificate", proofs)):
                self.samples[*key, metric, panel].append(statistics.fmean(deltas))

    def report(self):
        for row in self.matrix.values():
            row.update(
                mean=row["utility"] / row["roots"],
                regret=row["loss"] / row["roots"],
                optimal=row["hits"] / row["roots"],
            )
        samples = {}
        for key in self.pairs:
            for endpoint in ("payoff", "certificate"):
                k = (*key, endpoint)
                samples[k] = [self.samples[*k, p] for p in BLIND]
        require(len(samples) == 2 * FAMILY, "comparison family")
        tests = {k: paired(a + b) for k, (a, b) in samples.items()}
        corrected = holm({k: test.p for k, test in tests.items()})
        endpoints = {}
        for k, test in tests.items():
            a, b = map(statistics.fmean, samples[k])
            endpoints[k] = {
                "a": a,
                "b": b,
                "gain": test.mean,
                "lo": test.lo,
                "hi": test.hi,
                "p": test.p,
                "holm": corrected[k],
                "gain_ok": int(corrected[k] < 0.05 and min(a, b) > 0),
            }
        for key, row in self.pairs.items():
            task, candidate, control = key
            n = sum(map(len, samples[*key, "payoff"]))
            require(n == sum(SIZES[p] for p in BLIND), "pool count")
            risk = upper(row["bad_pools"], n, 0.05 / FAMILY)
            row.update(
                risk_upper=risk,
                risk_ok=int(risk < 0.05),
                lost_rate=row["win_to_loss"] / (8 * n),
                saved_rate=row["loss_to_win"] / (8 * n),
            )
            for panel in BLIND:
                x, y = (
                    self.matrix[task, method, panel] for method in (candidate, control)
                )
                fits = costs_under(x, y) and 100 * (x["plies"] + x["probes"]) <= 102 * (
                    y["plies"] + y["probes"]
                )
                row[f"work_{panel}"] = int(fits) if control != "zero" else "-"
            row["advantage"] = (
                int(
                    all(
                        (
                            row["work_a"],
                            row["work_b"],
                            row["risk_ok"],
                            endpoints[*key, "payoff"]["gain_ok"],
                        )
                    )
                )
                if control != "zero"
                else "-"
            )
        keys = "task candidate control"
        return {
            "matrix.tsv": table(
                "task method panel",
                "roots mean regret optimal solved solved_wins cert visits rows plies probes prefetched terminals long probe_ns ns",
                self.matrix,
            ),
            "groups.tsv": table(
                "task panel",
                "roots legal mixed repeats unpaired same_plan draw_ns solve_ns",
                self.groups,
            ),
            "tests.tsv": table(
                keys + " endpoint", "a b gain lo hi p holm gain_ok", endpoints
            ),
            "paired.tsv": table(
                keys,
                "changed better tied worse worst_drop lost new certified_decline other_decline win_to_draw draw_to_loss win_to_loss loss_to_win certified_flip other_flip lost_rate saved_rate bad_pools good_pools residual risk_upper risk_ok work_a work_b advantage",
                self.pairs,
            ),
            "mechanism.tsv": table(
                "task listed fewer",
                "lost native_visits long_visits guard_kept changed win_to_loss win_to_draw extra_visits extra_rows extra_plies recovered same_move final_loss",
                self.losses,
            ),
            "cases.tsv": table(
                keys + " kind",
                "panel pool slot before after old new certified prior_visits plan guard_trace",
                self.cases,
            ),
        }


def compare_records(path, repeat):
    def stable(line):
        fields = line.split(b"\t")
        if fields[0] == b"R":
            del fields[9:11]
        else:
            del fields[13:15]
        return fields

    for panel in SIZES:
        left, right = (base / f"{panel}.tsv.gz" for base in (path, repeat))
        require(not left.samefile(right), "same records")
        with gzip.open(left) as a, gzip.open(right) as b:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                require(stable(x) == stable(y), f"changed row {i} on {panel}")


def run(path, work, seeds, output):
    if not output:
        emit(HERE / "records.sha256", frozen.hashes(path, FILES), False)
    salts = frozen.register(path, work, seeds)
    study = Study()
    with tempfile.TemporaryDirectory() as tmp:
        programs = compile_checkers(Path(tmp))
        for panel in ("dev", "validation"):
            if work:
                frozen.collect(path, work, panel, salts[panel])
            study.scan(path, panel, salts[panel], programs)
        study.chosen, selection = select(study.matrix)
        freeze(path, selection, bool(work))
        if work:
            for panel in BLIND:
                frozen.collect(path, work, panel, salts[panel])
            frozen.register(path)
        for panel in BLIND:
            study.scan(path, panel, salts[panel], programs)
    report = study.report()
    report.update({f: (path / f).read_text() for f in META})
    report["records.sha256"] = frozen.hashes(path, FILES)
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for file, text in report.items():
        emit((output or HERE) / file, text, bool(output))
    print("Verified", sum(g["roots"] for g in study.groups.values()), "roots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--collect", type=Path, metavar="WORK")
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    require(not args.seeds or args.collect, "seeds require collection")
    require(not args.collect or args.out, "fresh results require output directory")
    run(args.records, args.collect, args.seeds, args.out)
    if args.repeat:
        compare_records(args.records, args.repeat)
