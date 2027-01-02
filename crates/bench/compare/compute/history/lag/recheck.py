# usage: python3 -BS recheck.py --records DIR [--retrained] [--write DIR]
"""Recompute every paired score. Reject incomplete records and premature test openings."""

import argparse
import gzip
import hashlib
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import build
import design_lag as d
import evidence
import gates
import timing
from design_lag import BUDGETS, CLOCKS, HERE, require


def manifest():
    files = {
        HERE / "protocol.md",
        HERE / "audit.md",
        HERE / "rust.sha256",
        HERE / "seeds.sha256",
        HERE / "worker.sha256",
        *HERE.glob("*.py"),
    }
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and Path(path).resolve().is_relative_to(HERE.parent):
            files.add(Path(path).resolve())
    return build.manifest(files)


def check_sources():
    build.verify()
    require(
        (HERE / "source.sha256").read_text() == manifest(), "analysis source mismatch"
    )
    return d.digest(HERE / "source.sha256")


def files(panel):
    return (f"{panel}.jsonl.gz", f"{panel}.cost", f"{panel}.json")


def read(folder, panel, bases, fixed):
    content, costs, _ = files(panel)
    work = d.jobs(panel, bases, fixed)
    with gzip.open(folder / content, "rt") as f, (folder / costs).open() as c:
        for (task, offset, request, label), line, clock in zip(work, f, c, strict=True):
            args, raw = json.loads(line)
            require(
                d.jsonline(args) == d.jsonline(request),
                "wrong seeds, order or readouts",
            )
            require(
                line == d.jsonline([args, raw]) and set(raw) == {"arms", "data"},
                "noncanonical row",
            )
            cost = json.loads(clock)
            require(clock == d.jsonline([task, offset, cost[2]]), "wrong cost order")
            yield task, request, label, raw, cost[2], line


def averages(samples):
    return tuple(
        "-" if row[0] is None else st.fmean(row) for row in zip(*samples, strict=True)
    )


class Review:
    def __init__(self, folder, source, retrained=False):
        self.folder = folder
        self.source = source
        self.output = {}
        self.trained = defaultdict(list)
        self.values = defaultdict(list)
        self.returns = defaultdict(list)
        self.fixed = {}
        self.opens = False
        self.costs = {}
        self.identities = []
        self.worker = None
        self.retrained = retrained

    def forecasts(self, panel, task, request, raw):
        for name, fit in zip(CLOCKS, raw["arms"], strict=True):
            for end, loss in zip(BUDGETS, evidence.losses(fit), strict=True):
                self.trained[panel, task, end, name].append(loss)
        return evidence.inspect(task, request, **raw)

    def evaluate(self, panel, bases):
        """Run the offline scorer only after collection. Count label and scoring time separately."""
        development = panel == "development"
        rows = defaultdict(list)
        self.costs[panel] = []
        scores = 0
        labels = 0
        identity = hashlib.sha256()
        for task, request, label, raw, cost, line in read(
            self.folder, panel, bases, self.fixed
        ):
            tuple(timing.unpack(cost))
            self.costs[panel].append(cost)
            identity.update(line.encode())
            table = None
            for end, xs, policies in self.forecasts(panel, task, request, raw):
                if table is None:
                    start = perf_counter_ns()
                    table = (
                        list(d.balanced(task, xs, label))
                        if development
                        else d.exact_table(task, xs)
                    )
                    labels += perf_counter_ns() - start
                start = perf_counter_ns()
                if development:
                    rows[task, end].append(
                        tuple(d.estimate(table, (row[0] for row in policies)))
                    )
                else:
                    _, q = d.backward(table)
                    visible = None if request["blind"] else raw["data"]["visible"]
                    values = [d.metrics(table, q, a, p, visible) for a, p in policies]
                    values.append(values[10 + self.fixed[task, end][1]])
                    for method, v in zip(d.ALL, values, strict=True):
                        self.values[panel, task, end, method].append(v)
                    self.returns[task, end].append([v[0] for v in values])
                scores += perf_counter_ns() - start
        self.identities.append(f"{identity.hexdigest()}  {panel}.jsonl\n")
        start = perf_counter_ns()
        if development:
            self.fixed, self.output["development.tsv"], self.output["selected.tsv"] = (
                d.tune(rows)
            )
        elif panel == "screen":
            self.opens, self.output["admission.tsv"], self.output["screen.tsv"] = (
                gates.screening(self.returns)
            )
            self.returns.clear()
        elif panel == "b":
            self.output["blind.tsv"], self.output["decisions.tsv"] = gates.test_results(
                self.returns
            )
        return {
            "labels": labels,
            "scoring": scores,
            "analysis": perf_counter_ns() - start,
        }

    def plan(self, panel, bases, worker):
        return {
            "panel": panel,
            "worker": worker,
            "source": self.source,
            "dispatch": d.digest(HERE / "dispatch.py"),
            "selection": None if panel == "development" else self.selection(),
            "jobs": [(t, i, r) for t, i, r, _ in d.jobs(panel, bases, self.fixed)],
        }

    def metadata(self, panel, bases):
        data, cost, run = files(panel)
        info = json.loads((self.folder / run).read_text())
        require(
            info["source"] == self.source
            and info["panel"] == panel
            and info["data"] == d.digest(self.folder / data)
            and info["cost"] == d.digest(self.folder / cost),
            "run identity",
        )
        if self.worker is None:
            self.worker = info["worker"]
        require(
            info["worker"] == self.worker and info["workers"] >= 1, "worker identity"
        )
        if not self.retrained:
            require(
                info["worker"] == (HERE / "worker.sha256").read_text().split()[0],
                "historical worker",
            )
        timing.times(
            [info[key] for key in ("elapsed", "parent", "children", "rss_kib")]
        )
        require(
            min(info["elapsed"], info["children"], info["rss_kib"]) > 0,
            "zero duration or memory",
        )
        plan = self.plan(panel, bases, self.worker)
        require(
            info["plan"] == hashlib.sha256(d.jsonline(plan).encode()).hexdigest()
            and info["dispatch"] == plan["dispatch"]
            and info["n"] == len(plan["jobs"]),
            "different packet",
        )
        require(
            info["selection"] == (None if panel == "development" else self.selection()),
            "selection binding",
        )

    def selection(self):
        return hashlib.sha256(self.output["selected.tsv"].encode()).hexdigest()

    def finish(self):
        self.output["fits.tsv"] = d.text(
            [
                (
                    "panel",
                    "task",
                    "updates",
                    "clock",
                    "n",
                    "huber",
                    "last112",
                    "last",
                    "unsupported",
                    "copies",
                ),
                *((*k, len(v), *averages(v)) for k, v in self.trained.items()),
            ]
        )
        self.output["policies.tsv"] = d.text(
            [
                (
                    "panel",
                    "task",
                    "updates",
                    "method",
                    "n",
                    "return",
                    "stage_zero",
                    "regret",
                    "hit",
                    "agreement",
                    "gap_error",
                    "unsupported",
                    "se",
                ),
                *(
                    (*k, len(v), *averages(v), gates.se([r[0] for r in v]))
                    for k, v in self.values.items()
                ),
            ]
        )
        self.output["costs.tsv"] = timing.summary(self.costs)
        self.output["observations.sha256"] = "".join(self.identities)
        expected = {part for panel in self.costs for part in files(panel)}
        require(
            {p.name for p in self.folder.iterdir()} == expected,
            "extra or missing files",
        )
        self.output["records.sha256"] = "".join(
            f"{d.digest(self.folder / p)}  {p}\n" for p in sorted(expected)
        )
        return self.output


def report(folder, retrained=False):
    review = Review(folder, check_sources(), retrained)
    for panel in d.PANELS:
        if panel == "a" and not review.opens:
            break
        bases = list(d.seedset(HERE, (*review.costs, panel)))[-1]
        review.metadata(panel, bases)
        started = perf_counter_ns()
        measured = review.evaluate(panel, bases)
        print(
            panel, measured, "review_ns", perf_counter_ns() - started, file=sys.stderr
        )
    return review.finish()


def compare(output, folder, retrained):
    for name, content in output.items():
        if retrained and name in ("costs.tsv", "records.sha256"):
            continue
        require((folder / name).read_text() == content, f"different {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--retrained", action="store_true")
    group.add_argument(
        "--write", type=Path, help="export a first analysis to a fresh directory"
    )
    args = parser.parse_args()
    output = report(args.records, args.retrained)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, entry in output.items():
            (args.write / name).write_text(entry)
    else:
        compare(output, HERE, args.retrained)
    print(output["admission.tsv"], end="")


if __name__ == "__main__":
    main()
