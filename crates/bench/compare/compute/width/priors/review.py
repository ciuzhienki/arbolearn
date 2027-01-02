"""Select on development and validation, then audit both blind panels together."""

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import design
from audit import Batch
from choose import choose, shortlist
from evidence import upper
from inference import holm, paired
from measure import Cell, Contrast, render
from plan import POOL, require
from records import Cost, read_panel, winners

BLIND = ("blind-a", "blind-b")


def train(records, salts, costs, repeat=None):
    def load(panel):
        data = defaultdict(list)
        for sample in read_panel(records, salts, panel, costs, repeat):
            key = sample.task, sample.budget
            if sample.depth == winners()[key][2]:
                data[key].append(sample)
        require(data.keys() == winners().keys(), "missing training group")
        return data

    # Read no validation labels until the development ranking is complete.
    finalists = shortlist(load("dev"))
    return choose(finalists, load("validation"))


def freeze(records):
    salts, _ = design.read(records)
    _, text = train(records, salts, defaultdict(Cost))
    design.save(records / "selected.tsv", text)
    design.save(records / "frozen.json", design.as_json(design.lock(records)))


def schedules(sample, gates):
    _, cap, depth = winners()[sample.task, sample.budget]
    plans = {name: rule.assign(sample.features) for name, rule in gates.items()}
    adaptive = plans["adaptive"]
    plans["shift"] = adaptive[1:] + adaptive[:1]
    original = "original" if depth == sample.depth else "original_cap"
    plans[original] = [cap] * POOL
    plans.update({f"k{k}": [k] * POOL for k in design.widths(sample.task)})
    return plans


class Results:
    def __init__(self):
        self.cells = defaultdict(Cell)
        self.counts = defaultdict(Counter)
        self.pairs = defaultdict(Contrast)
        self.changed = Counter()

    def add(self, panel, sample, choices):
        key = sample.task, sample.budget, sample.depth
        plans = schedules(sample, choices[key[:2]])
        selections = {name: sample.select(caps) for name, caps in plans.items()}
        batch = Batch(
            sample.task, sample.number, sample.budget, sample.inputs, selections, {}, ()
        )
        for name, results in selections.items():
            if not sample.depth:
                require(
                    all(d.recurrent == sample.budget for d in results),
                    "unmatched calls",
                )
            for group in (panel, "both"):
                cell = group, *key, name
                self.cells[cell].add(sample.inputs, results, None)
                self.counts[cell].update(plans[name])
        controls = (
            "fixed",
            "shift",
            "original" if "original" in plans else "original_cap",
        )
        for arm, peers in [
            ("adaptive", controls),
            ("entropy", ("fixed",)),
            ("overlap", ("fixed",)),
        ]:
            for peer in peers:
                comparison = *key, arm, peer
                self.pairs[comparison].add(panel, batch, arm, peer)
                self.changed[comparison] += sum(
                    a != b for a, b in zip(plans[arm], plans[peer], strict=True)
                )

    def matrix(self):
        rows = []
        for key, cell in sorted(self.cells.items()):
            counts = self.counts[key]
            require(sum(counts.values()) == cell.n, "width count")
            rows.append(
                [
                    *key,
                    *cell.row(key[2])[:-2],
                    *(counts[k] for k in design.widths(key[1])),
                ]
            )
        return render(
            "panel task B horizon policy roots width admitted tried hits return regret visits initial recurrent expired cached mean_depth k2 k3 k4 k6 k8 k16 full",
            rows,
        )

    def comparisons(self, choices):
        family = {}
        results = {}
        for key, pair in sorted(self.pairs.items()):
            task, budget, horizon, arm, peer = key
            a, b = (pair.by_panel[p] for p in BLIND)
            require(len(a) == len(b) == design.PANELS["blind-a"], "unequal panels")
            n = len(a) + len(b)
            effect = paired(a + b)
            cost = paired(pair.cost)
            if not horizon:
                require(pair.cost.count(0) == n, "lost recurrent rows")
            primary = (
                arm == "adaptive"
                and peer in design.CONTROLS
                and horizon == winners()[task, budget][2]
            )
            if primary:
                family[key] = effect.p
            results[key] = [
                *key,
                n,
                st.fmean(a),
                st.fmean(b),
                effect.mean,
                effect.lo,
                effect.hi,
                self.changed[key],
                pair.wins,
                n * POOL - pair.wins - pair.losses,
                pair.losses,
                pair.severe,
                pair.unsafe,
                upper(pair.unsafe, n, 0.05),
                upper(pair.unsafe, n, 0.05 / design.FAMILY) if primary else "-",
                pair.worst,
                *pair.where,
                cost.mean,
                cost.lo,
                cost.hi,
                pair.cost.count(0),
                int(primary),
            ]
        require(len(family) == design.FAMILY, "primary hypotheses")
        adjusted = holm(family)
        passed = {}
        for key, row in results.items():
            if key in adjusted:
                passed[key] = adjusted[key] < 0.05 and all(
                    st.fmean(self.pairs[key].by_panel[p]) < 0 for p in BLIND
                )
                row.extend((family[key], adjusted[key], int(passed[key])))
            else:
                row.extend(("-", "-", "-"))
        settings = []
        for (task, budget), (_, _, depth) in sorted(winners().items()):
            rule = choices[task, budget]["adaptive"]
            keys = [(task, budget, depth, "adaptive", peer) for peer in design.CONTROLS]
            wins = [int(passed[k]) for k in keys]
            degenerate = rule.low == rule.high
            settings.append(
                [
                    task,
                    budget,
                    depth,
                    rule.feature,
                    int(degenerate),
                    *wins,
                    int(not degenerate and all(wins)),
                    *(st.fmean(self.pairs[k].cost) for k in keys),
                ]
            )
        return render(
            "task B horizon policy control pools A B_panel delta lo hi changed_width wins ties losses severe affected upper simultaneous_upper worst panel pool slot state old new rows rows_lo rows_hi matched primary p holm improves",
            results.values(),
        ), render(
            "task B horizon feature degenerate vs_fixed vs_original vs_shift improves rows_fixed rows_original rows_shift",
            settings,
        )


def receipts(path, binary=None):
    result = {}
    for panel in design.PANELS:
        archive = path / f"{panel}.tsv.gz"
        data = json.loads(archive.with_suffix(".json").read_text())
        require(
            data["panel"] == panel and data["architecture"] and data["workers"] > 0,
            "worker receipt",
        )
        require(data["sha256"] == design.digest(archive.read_bytes()), "archive digest")
        if binary is not None:
            require(data["binary"] == binary, "wrong binary")
        result[panel] = data
    return result


def analyze(records, repeat=None):
    salts, binary = design.read(records)
    design.verify_lock(records)
    manifest = {
        "panels": receipts(records, binary),
        "repeat": None,
        "files": {
            name: design.digest((records / name).read_bytes())
            for name in (
                "frozen.json",
                "registration.json",
                "seeds.json",
                "selected.tsv",
            )
        },
    }
    if repeat:
        require(not records.samefile(repeat), "same repeat directory")
        second = receipts(repeat)
        for p, row in second.items():
            require(
                row["sha256"] != manifest["panels"][p]["sha256"],
                "identical repeat archive",
            )
        manifest["repeat"] = second
    costs = defaultdict(Cost)
    choices, text = train(records, salts, costs, repeat)
    require(text == (records / "selected.tsv").read_text(), "selection mismatch")
    result = Results()
    for panel in BLIND:
        for sample in read_panel(records, salts, panel, costs, repeat):
            result.add(panel, sample, choices)
    comparisons, settings = result.comparisons(choices)
    tables = {
        "matrix.tsv": result.matrix(),
        "paired.tsv": comparisons,
        "settings.tsv": settings,
        "costs.tsv": render(
            "panel task pools observations signals decisions visits initial recurrent fit_ns search_ns",
            [[*key, *c.values()] for key, c in sorted(costs.items())],
        ),
    }
    manifest["files"].update(
        {name: design.digest(text.encode("ascii")) for name, text in tables.items()}
    )
    tables["repeated.json" if repeat else "summary.json"] = design.as_json(manifest)
    return tables


def report(records, out, repeat):
    tables = analyze(records, repeat)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        path = out / name
        if path.exists():
            require(path.read_bytes() == text.encode("ascii"), f"changed {name}")
        else:
            design.save(path, text)
        print(name, design.digest(text.encode("ascii")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    select = modes.add_parser("select")
    select.set_defaults(command=freeze)
    summary = modes.add_parser("report")
    summary.add_argument("--out", type=Path, required=True)
    summary.add_argument("--repeat", type=Path)
    summary.set_defaults(command=report)
    for mode in (select, summary):
        mode.add_argument("--records", type=Path, required=True)
    options = vars(parser.parse_args())
    options.pop("command")(**options)
