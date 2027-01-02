"""Pair the policies with full win, draw and loss labels at each service size."""

import math
from dataclasses import dataclass
from fractions import Fraction
from statistics import median

if __package__:
    from . import plan
    from .training.source import require
else:
    import plan
    from training.source import require


def played(block):
    if "labels" in block:
        return {i: next(iter(v)) for i, v in block["labels"].items()}
    return {i: r["action"] for i, r in block["rows"].items()}


def identity(block):
    if "labels" in block:
        return block["labels"]
    return {
        i: (r["action"], r["counts"], r["transitions"], r["depth"])
        for i, r in block["rows"].items()
    }


def chunks(a):
    require(len(a) % 32 == 0, "incomplete quality group")
    return [sum(a[i : i + 32]) / 32 for i in range(0, len(a), 32)]


@dataclass
class Sample:
    name: str
    budget: int
    size: int
    labels: dict
    audit: list
    first: list
    second: list

    @property
    def cell(self):
        return self.name, self.budget

    @property
    def actions(self):
        pairs = [item for block in self.audit for item in played(block).items()]
        require(
            [i for i, _ in pairs] == list(range(len(pairs))), "misaligned root index"
        )
        return [a for _, a in pairs]

    def outcomes(self):
        values = [self.labels[i][a] for i, a in enumerate(self.actions)]
        return [max(self.labels[i].values()) - v for i, v in enumerate(values)]

    def severe(self):
        return [int(x == 2) for x in self.outcomes()]

    def times(self, tag=None):
        if tag:
            return [r["ns"] for r in getattr(self, tag)]
        return [a["ns"] + b["ns"] for a, b in zip(self.first, self.second, strict=True)]

    def row(self, stage, mismatch):
        scores = self.outcomes()
        actions = self.actions
        n = len(scores)
        row = {
            "stage": stage,
            "method": self.name,
            "budget": self.budget,
            "batch": self.size,
            "roots": n,
            "return_mean": sum(self.labels[i][a] for i, a in enumerate(actions)) / n,
            "regret": sum(scores) / n,
            "optimal": scores.count(0),
            "severe": scores.count(2),
            "losses": sum(self.labels[i][a] < 0 for i, a in enumerate(actions)),
            "worst": max(scores),
            "changed": mismatch,
        }
        rows = {i: r for block in self.audit for i, r in block.get("rows", {}).items()}
        report = {
            key: None
            for key in (
                "best_seen",
                "best_fraction",
                "target_mass",
                "root_width",
                "depth",
                "transitions",
                "terminal",
                "rows",
                "distinct",
                "waves",
                "calls",
                "sync_boundaries",
                "mean_batch",
                "peak_batch",
                "model_fraction",
                "transitions_s",
            )
        }
        if rows:
            hit, fraction, mass, visited = 0, 0.0, 0.0, 0
            for i, item in rows.items():
                labels = self.labels[i]
                best = max(labels.values())
                optimal = [a for a, v in labels.items() if v == best]
                found = sum(item["counts"][a] > 0 for a in optimal)
                hit += int(found > 0)
                fraction += found / len(optimal)
                mass += math.fsum(item["policy"][a] for a in optimal)
                visited += sum(k > 0 for k in item["counts"].values())
            report.update(
                best_seen=hit,
                best_fraction=fraction / n,
                target_mass=mass / n,
                root_width=visited / n,
                depth=sum(v["depth"] for v in rows.values()) / n,
                transitions=sum(v["transitions"] for v in rows.values()),
                terminal=sum(r["terminal"] for r in self.audit),
                rows=sum(sum(r["calls"]) for r in self.audit),
                distinct=sum(r["unique"] for r in self.audit),
                waves=sum(r["waves"] for r in self.audit),
                calls=sum(len(r["calls"]) for r in self.audit),
                peak_batch=max(max(r["calls"]) for r in self.audit),
            )
            report["sync_boundaries"] = report["calls"]
            report["mean_batch"] = report["rows"] / report["calls"]
        else:
            report.update(rows=0, distinct=0, waves=0, calls=0, sync_boundaries=0)
        clocks = {
            "median_ms": None,
            "p95_ms": None,
            "total_ms": None,
            "decisions_s": None,
        }
        if self.first:
            times = sorted(self.times())
            seconds = sum(times) / 2e9
            clocks.update(
                median_ms=median(times) / 2e6,
                p95_ms=times[math.ceil(0.95 * len(times)) - 1] / 2e6,
                total_ms=seconds * 1000,
                decisions_s=n / seconds,
            )
            if rows:
                report["model_fraction"] = sum(
                    b["model_ns"] for b in self.first + self.second
                ) / sum(times)
                report["transitions_s"] = report["transitions"] / seconds
        return row | report | clocks


def group(stage, selected, labels, requests, replies):
    count = plan.SIZE[stage]
    require(list(labels) == list(range(count)), "missing labels")
    for row in labels.values():
        require(len(set(row.values())) > 1, "uninformative root")
    methods = plan.cells(stage, selected)
    table = {}
    for batch, total in [(32, count), (1, count // 8)]:
        if stage == "dev-a" and batch == 1:
            continue
        for name, budget in methods:
            blocks = {}
            for tag in ("audit", "first", "second"):
                entries = [
                    q
                    for q in requests
                    if (q.name, q.budget, q.n, q.tag) == (name, budget, batch, tag)
                ]
                if stage == "dev-a" and tag != "audit":
                    require(not entries, "unexpected tuning clocks")
                else:
                    require(
                        [q.start for q in entries] == list(range(0, total, batch)),
                        "coverage",
                    )
                blocks[tag] = [replies[q.key] for q in entries]
            sample = Sample(name, budget, batch, labels, **blocks)
            require(len(sample.actions) == total, "wrong action count")
            for tag in (sample.first, sample.second):
                for i, block in enumerate(tag):
                    audit = sample.audit[i]
                    require(
                        identity(audit) == identity(block), "unstable decision or work"
                    )
                    for key in ("calls", "terminal", "waves"):
                        require(
                            audit.get(key) == block.get(key), "unstable batch shape"
                        )
            table[(name, budget, batch)] = sample
    return table


def tune(table):
    selected = {}
    for b in plan.BUDGETS:
        result = {}
        for category, names in plan.CLASSES.items():

            def order(name, b=b):
                scores = table[name, b, 32].outcomes()
                return sum(scores), scores.count(2)

            result[category] = min(names, key=order)
        selected[str(b)] = result
    return selected


def time_ratio(sample, other, tag=None):
    x, y = sample.times(tag), other.times(tag)
    require(
        bool(x) and len(x) == len(y) and sample.size == other.size, "unpaired times"
    )
    if sample.size == 32:
        return Fraction(sum(x), sum(y))
    return median(Fraction(a, b) for a, b in zip(x, y, strict=True))


def discrepancy(table, cell):
    small = table[*cell, 1].actions
    full = table[*cell, 32].actions
    return sum(a != b for a, b in zip(small, full[: len(small)], strict=True))


def compare(table, cell, reference, n):
    a, b = table[*cell, n], table[*reference, n]
    x, y = table[*cell, 32], table[*reference, 32]
    loss = [s - t for s, t in zip(x.outcomes(), y.outcomes(), strict=True)]
    severe = [s - t for s, t in zip(x.severe(), y.severe(), strict=True)]
    worst = max(loss)
    diffs = {
        "regret": Fraction(sum(loss), len(loss)),
        "severe": Fraction(sum(severe), len(severe)),
        "better": sum(t < 0 for t in loss),
        "worse": sum(t > 0 for t in loss),
        "worst": worst,
        "example": loss.index(worst) if worst > 0 else None,
        "ratio": time_ratio(a, b),
        "first": time_ratio(a, b, "first"),
        "second": time_ratio(a, b, "second"),
        "total": Fraction(sum(a.times()), sum(b.times())),
        "same_work": sum(
            "rows" in one
            and "rows" in two
            and one["terminal"] == two["terminal"]
            and sum(one["calls"]) == sum(two["calls"])
            and all(
                x["transitions"] == two["rows"][i]["transitions"]
                for i, x in one["rows"].items()
            )
            for one, two in zip(a.audit, b.audit, strict=True)
        ),
    }
    return diffs, loss, severe


def bounds(seed, table, cell, reference, n, loss, severe):
    if __package__:
        from .intervals import upper
    else:
        from intervals import upper
    times = list(
        zip(table[*cell, n].times(), table[*reference, n].times(), strict=True)
    )
    return upper(seed, n, chunks(loss), chunks(severe), times)


def valid(objective, regret, severe, ratio):
    quality = objective == "quality"
    if isinstance(ratio, float):
        return (
            regret <= (-0.04 if quality else 0.02)
            and severe <= 0.02
            and ratio <= (1.2 if quality else 0.8)
        )
    return (
        regret <= (Fraction(-1, 25) if quality else Fraction(1, 50))
        and severe <= Fraction(1, 50)
        and ratio <= (Fraction(6, 5) if quality else Fraction(4, 5))
    )


def assess(stage, seed, table, selected, previous=None):
    require(stage in ("dev-b", "validation", "blind"), "no gate in tuning")
    choices, contrasts, screen = [], [], []
    for budget in plan.BUDGETS:
        menu = selected[str(budget)]
        fixed = (menu["tree"], budget)
        trees = list(dict.fromkeys([fixed, ("T16", budget)]))
        controls = [
            v
            for v in plan.cells(stage, selected)
            if (
                v[0] in ("Z", "A", "D", "M16") or (v[1] < budget and v[0] in plan.TREES)
            )
            and v not in trees
        ]
        for category in ("posterior", "flat"):
            cell = (menu[category], budget)
            for n in (32, 1):
                key = {"method": cell[0], "budget": budget, "batch": n}
                if previous is not None and key != {k: previous[k] for k in key}:
                    continue
                metrics = {}
                uncert = {}
                displaced = []
                mismatch = discrepancy(table, cell) if n == 1 else 0
                for other in trees + controls:
                    diff, loss, severe = compare(table, cell, other, n)
                    metrics[other] = diff
                    if n == 1:
                        mismatch += discrepancy(table, other)
                    if other in controls:
                        if other[0] == "D":
                            veto = diff["ratio"] >= Fraction(5, 6)
                        else:
                            veto = diff["ratio"] >= 1 and diff["regret"] >= Fraction(
                                -1, 50
                            )
                        if veto:
                            displaced.append(f"{other[0]}/{other[1]}")
                    limit = (None, None, None)
                    if stage == "blind" and other in trees:
                        limit = bounds(seed, table, cell, other, n, loss, severe)
                        uncert[other] = limit
                    contrasts.append(
                        dict(
                            stage=stage,
                            **key,
                            reference=other[0],
                            ceiling=other[1],
                            **diff,
                            regret_upper=limit[0],
                            severe_upper=limit[1],
                            ratio_upper=limit[2],
                        )
                    )
                for objective in ("quality", "speed"):
                    if previous is not None and previous["objective"] != objective:
                        continue
                    passed = all(
                        valid(objective, d["regret"], d["severe"], d["ratio"])
                        for k, d in metrics.items()
                        if k in trees
                    )
                    interval = all(valid(objective, *v) for v in uncert.values())
                    advance = passed and interval and not displaced and mismatch == 0
                    screen.append(
                        dict(
                            stage=stage,
                            **key,
                            objective=objective,
                            trees=passed,
                            confirmed=interval if uncert else None,
                            shape_changes=mismatch,
                            veto=",".join(displaced) or "-",
                            advance=advance,
                        )
                    )
                    if advance:
                        order = (
                            objective != "quality",
                            metrics[fixed]["regret"],
                            metrics[fixed]["ratio"],
                            budget,
                            n != 32,
                            category != "posterior",
                        )
                        choices.append((order, dict(**key, objective=objective)))
    require(bool(screen), "unrecognized choice")
    return min(choices)[1] if choices else None, contrasts, screen
