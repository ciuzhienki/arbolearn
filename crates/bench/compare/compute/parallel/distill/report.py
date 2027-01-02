# usage: python3 -BS report.py --records DIRECTORY [--build DIRECTORY] [--retrained]
"""Rebuild the decision, accounting, and independent checks from compact policy records."""

import argparse
import math
import statistics as st
from collections import defaultdict
from itertools import chain

from capture import (
    HERE,
    ROOT,
    SIZES,
    TASKS,
    Path,
    check_manifest,
    collect,
    digest,
    inspect,
    requests,
)
from proof import CONTROLS, SCALE, require

T15 = 2.8366274760941184
SEVERE = math.ceil(SCALE * 0.025)


def text(rows):
    def value(x):
        if isinstance(x, float):
            require(math.isfinite(x), "summary")
            return f"{x:.12g}"
        return str(x)

    return "".join("\t".join(map(value, row)) + "\n" for row in rows)


def choose(scores):
    selected = {}
    grid = [("task", "student", "low", "high", "chosen")]
    for task in TASKS:
        rates = ""
        for tag in "CSF":
            data = [scores["development", task, tag + str(rate), 0] for rate in (0, 1)]
            require(
                all(len(a) == 8 and all(len(v) == 32 for v in a) for a in data),
                "development",
            )
            totals = [sum(chain.from_iterable(a)) for a in data]
            pick = int(totals[1] > totals[0])
            rates += str(pick)
            grid.append((task, tag, *(t / (256 * SCALE) for t in totals), pick))
        selected[task] = rates
    return selected, grid


def paired(left, right):
    changes = [
        [x - y for x, y in zip(a, b, strict=True)]
        for a, b in zip(left, right, strict=True)
    ]
    samples = [st.fmean(v) / SCALE for v in changes]
    require(
        len(samples) == 16 and all(len(row) == 64 for row in changes),
        "independent blocks",
    )
    delta = st.fmean(samples)
    half = T15 * st.stdev(samples) / 4
    paths = sorted(chain.from_iterable(changes))
    return (
        st.fmean(samples[:8]),
        st.fmean(samples[8:]),
        delta,
        delta - half,
        delta + half,
        sum(x < 0 for x in samples),
        sum(x < 0 for x in paths),
        sum(x <= -SEVERE for x in paths),
        st.fmean(paths[:52]) / SCALE,
        min(paths) / SCALE,
    )


def recover(bill, cost, alternative):
    return math.ceil(bill / (alternative - cost)) if cost < alternative else "none"


class Results:
    def __init__(self):
        self.scores = defaultdict(list)
        self.bills = defaultdict(list)
        self.time = defaultdict(list)
        self.work = defaultdict(list)
        self.teacher = defaultdict(list)
        self.diagnostics = defaultdict(list)

    def add(self, panel, task, row, observed, quality, ns, collisions, err):
        for (key, domain), results in observed.items():
            self.scores[panel, task, key, domain].append(results)
            self.time[panel, task, key, domain].append(
                ns["deploy"][key][domain] / len(results)
            )
            self.work[panel, task, key, domain].append(
                [collisions[key, domain], *row["deploy"][key][domain][1]]
            )
        self.diagnostics[panel, task].append((err, collisions[0], collisions.get(1, 0)))
        for tag in "CSF":
            solved, regret = quality[tag]
            label = ns["prepare"][tag]
            train = sum(
                ns["prepare"][key] for key in row["networks"] if key.startswith(tag)
            )
            validation = (
                sum(
                    ns["deploy"][key][0]
                    for key in row["networks"]
                    if key.startswith(tag)
                )
                if panel in ("development", "validation")
                else 0
            )
            self.bills[panel, task, tag].append(
                ns["behavior"] + ns["paths"] + label + train + validation
            )
            self.teacher[panel, task, tag].append(
                (
                    solved,
                    regret / SCALE,
                    collisions["forced"],
                    ns["paths"],
                    ns["behavior"],
                    label,
                    train,
                    validation,
                    *row["teachers"][tag]["work"],
                )
            )

    def summary(self, selected):
        work = "roots edges reward_reads visits actions covered peak_nodes"
        labels = [
            (
                "panel task teacher optimal regret forced paths behavior label fit validation "
                + work
            ).split()
        ]
        costs = [("panel task policy shift ns_per_path invalid " + work).split()]
        means = [
            ["task", "shift", "policy", "mean", "regret", "severe", "worst_shortfall"]
        ]
        pairs = [
            [
                "task",
                "shift",
                "student",
                "a",
                "b",
                "delta",
                "low",
                "high",
                "block_losses",
                "losses",
                "severe",
                "tail",
                "worst",
            ]
        ]
        secondary = [["task", "student", "reference", "delta", "low", "high", "pass"]]
        bills = [
            [
                "task",
                "student",
                "dev_ns",
                "validation_ns",
                "fit_ns",
                "bill_ns",
                "per_path",
                "dp",
                "search",
                "reuse",
                "vs_dp",
                "vs_search",
                "vs_reuse",
                "fit_dp",
                "fit_search",
                "fit_reuse",
                "quality",
                "cost",
                "pass",
            ]
        ]
        checks = [
            ["panel", "task", "max_error", "shared_states", "shifted_shared_states"]
        ]
        for k, rows in sorted(self.diagnostics.items()):
            err, seen, shift = zip(*rows, strict=True)
            checks.append((*k, max(err), sum(seen), sum(shift)))
        for k, rows in sorted(self.teacher.items()):
            vals = [st.fmean(v) for v in zip(*rows, strict=True)]
            labels.append((*k, vals[0] / 1024, vals[1] / 1024, *vals[2:]))
        for k, rows in sorted(self.work.items()):
            costs.append(
                (
                    *k,
                    st.fmean(self.time[k]),
                    *(st.fmean(v) for v in zip(*rows, strict=True)),
                )
            )
        for task in TASKS:
            aliases = {t: t + r for t, r in zip("CSF", selected[task], strict=True)}
            for domain in range(2):
                values = {}
                score = {}
                severe = {}
                for tag in (*CONTROLS, "C", "S", "F"):
                    key = aliases.get(tag, tag)
                    all_paths = (
                        self.scores["a", task, key, domain]
                        + self.scores["b", task, key, domain]
                    )
                    values[tag] = all_paths
                    score[tag] = st.fmean(chain.from_iterable(all_paths)) / SCALE
                for tag, paths in values.items():
                    gap = [
                        v - x
                        for a, b in zip(values["dp"], paths, strict=True)
                        for v, x in zip(a, b, strict=True)
                    ]
                    require(len(gap) == 1024 and min(gap) >= 0, "optimal policy")
                    severe[tag] = sum(g >= SEVERE for g in gap)
                    means.append(
                        (
                            task,
                            domain,
                            tag,
                            score[tag],
                            score["dp"] - score[tag],
                            severe[tag],
                            max(gap) / SCALE,
                        )
                    )
                for tag in "SF":
                    pair = paired(values[tag], values["C"])
                    secondary.extend(sensitivity(task, tag, values, domain))
                    if domain:
                        pairs.append((task, domain, tag, *pair[:3], "", "", *pair[5:]))
                    else:
                        pairs.append((task, domain, tag, *pair))
        for task in TASKS:

            def price(tag, task=task):
                return st.fmean(
                    self.time["a", task, tag, 0] + self.time["b", task, tag, 0]
                )

            for tag, rate in zip("SF", selected[task][1:], strict=True):
                dev = sum(self.bills["development", task, tag])
                val = sum(self.bills["validation", task, tag])
                fresh = st.fmean(
                    self.bills["a", task, tag] + self.bills["b", task, tag]
                )
                total = dev + val + fresh
                path = price(tag + rate)
                refs = list(map(price, ("dp", "search", "reuse")))
                count = [recover(total, path, y) for y in refs]
                ok = all(
                    isinstance(count[i], int) and count[i] <= 100000 for i in (0, 2)
                )
                secondary_pass = all(
                    r[-1] for r in secondary[1:] if r[:2] == (task, tag)
                )
                quality = gate(task, tag, means[1:], pairs[1:]) and secondary_pass
                bills.append(
                    (
                        task,
                        tag,
                        dev,
                        val,
                        fresh,
                        total,
                        path,
                        *refs,
                        *count,
                        *(recover(fresh, path, y) for y in refs),
                        int(quality),
                        int(ok),
                        int(quality and ok),
                    )
                )
        return {
            "teachers": labels,
            "secondary": secondary,
            "deployment": costs,
            "returns": means,
            "pairs": pairs,
            "break_even": bills,
            "audit": checks,
        }


def sensitivity(task, tag, values, shift):
    block = {k: [st.fmean(v) / SCALE for v in rows] for k, rows in values.items()}
    require(len(block[tag]) == 16, "paired sensitivity")
    for k in ("C",) if shift else ("search", "reuse", "C", "greedy", "improve"):
        recovery = not shift and k not in ("search", "reuse")
        changes = [
            x - (0.8 * z + 0.2 * y if recovery else y)
            for x, y, z in zip(block[tag], block[k], block["dp"], strict=True)
        ]
        delta = st.fmean(changes)
        half = 3.71289610166862 * st.stdev(changes) / 4
        ref = "shift" if shift else k
        yield (
            task,
            tag,
            ref,
            delta,
            delta - half,
            delta + half,
            int(delta - half >= (0 if recovery else -0.002)),
        )


def gate(task, tag, means, pairs):
    values = {(d, k): (m, n) for t, d, k, m, _, n, _ in means if t == task}
    pair = next(row for row in pairs if row[:3] == (task, 0, tag))
    base = max(values[0, k][0] for k in ("C", "greedy", "improve"))
    value = values[0, tag][0]
    return (
        min(pair[3], pair[4], pair[6]) > 0
        and pair[5] >= 0.002
        and value > base
        and value - base >= 0.8 * (values[0, "dp"][0] - base)
        and values[1, tag][0] >= values[1, "C"][0]
        and all(values[d, tag][1] <= values[d, "C"][1] for d in (0, 1))
    )


def main(opt):
    for lock in ("source.sha256", "rust.sha256"):
        check_manifest(HERE / lock, ROOT)
    folder = opt.records
    if opt.build:
        folder.mkdir(parents=True, exist_ok=False)
    else:
        check_manifest(folder / "records.sha256", folder)
        if not opt.retrained:
            require(
                digest(folder / "records.sha256")
                == (HERE / "receipt.sha256").read_text().strip(),
                "original receipt",
            )

    def save(name, content):
        dest = HERE / name
        if opt.freeze:
            with dest.open("x") as f:
                f.write(content)
        require(dest.read_text() == content, name)

    chosen = {}
    result = Results()
    hashes = []
    seen = set()
    for names in (("development",), ("validation",), ("a", "b")):
        jobs = {name: list(requests(name, chosen, seen)) for name in names}
        if opt.build:
            for name, args in jobs.items():
                collect(opt.build, folder, name, args)
        for name, args in jobs.items():
            for record in inspect(folder, name, args, hashes):
                result.add(name, *record)
            if name == "development":
                chosen, grid = choose(result.scores)
                save("selection.tsv", text(grid))
            print("verified", name, hashes[-1].strip(), flush=True)
    save("observations.sha256", "".join(hashes))
    for name, table in result.summary(chosen).items():
        if opt.retrained and name in ("teachers", "deployment", "break_even"):
            continue
        save(name + ".tsv", text(table))
    if opt.build:
        with (folder / "records.sha256").open("x") as f:
            for p in sorted(folder.iterdir()):
                if p.name != "records.sha256":
                    print(digest(p), p.name, sep="  ", file=f)
    expected = {n + suffix for n in SIZES for suffix in (".json", ".jsonl.gz")}
    require(
        {p.name for p in folder.iterdir()} == expected | {"records.sha256"},
        "membership",
    )
    if not opt.retrained:
        save("receipt.sha256", digest(folder / "records.sha256") + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--build", type=Path)
    cli.add_argument("--retrained", action="store_true")
    cli.add_argument("--freeze", action="store_true")
    options = cli.parse_args()
    require(not options.freeze or options.build, "freeze requires collection")
    require(
        not options.build or options.freeze != options.retrained,
        "select exactly one collection mode",
    )
    main(options)
