"""Compare predicted and exact probabilities on all and chosen commands."""

from collections import defaultdict

from evidence import HERE, hazard, panels, require, risk

GROUPS = {"history": (3277001, 3387001), "fresh": (4077001, 4187001)}


class Totals:
    def __init__(self):
        self.count = self.risky = 0
        self.predicted = self.actual = self.square = 0.0
        self.raw_square = 0.0

    def add(self, n, hits, truth):
        require(0 <= hits <= n and n > 0, "invalid sample")
        p = risk(n, hits)
        self.count += 1
        self.risky += int(truth > 0)
        self.predicted += p
        self.actual += truth
        self.square += (p - truth) ** 2
        self.raw_square += (hits / n - truth) ** 2

    def result(self):
        n = self.count
        if not n:
            return (0, 0, "", "", "", "")
        return (
            n,
            self.risky,
            self.predicted / n,
            self.actual / n,
            (self.square / n) ** 0.5,
            (self.raw_square / n) ** 0.5,
        )


def aggregate(starts):
    groups = defaultdict(Totals)
    for first in starts:
        for _, _, cap, roots in panels(HERE / f"roots-{first}.csv.xz", first, 128):
            for rule in ("adaptive", "uniform"):
                for s, root in enumerate(roots[rule]):
                    for record in root.rows:
                        n, hits = record.n + record.visits, record.hits + record.whole
                        truth = hazard(s, record.action)
                        scopes = (
                            ("menu", "chosen")
                            if root.chosen == record.action
                            else ("menu",)
                        )
                        for scope in scopes:
                            for limit in (str(cap), "both"):
                                for kind in ("all", "clean" if not hits else "hit"):
                                    groups[limit, rule, scope, kind].add(n, hits, truth)
    for rule in ("adaptive", "uniform"):
        for scope, total in [("menu", (148 + 158) * 2), ("chosen", 37 * 4)]:
            for cap in ("both", "96", "768"):
                all_rows, clean, hit = [
                    groups[cap, rule, scope, key] for key in ("all", "clean", "hit")
                ]
                require(
                    all_rows.count
                    == total * 128 * len(starts) // (1 if cap == "both" else 2),
                    "command count",
                )
                require(
                    all_rows.count == clean.count + hit.count
                    and all_rows.risky == clean.risky + hit.risky
                    and hit.risky == hit.count,
                    "hit count",
                )
    return groups


if __name__ == "__main__":
    print(
        "phase",
        "cap",
        "rule",
        "scope",
        "samples",
        "count",
        "risky",
        "predicted",
        "actual",
        "rmse",
        "frequency_rmse",
        sep="\t",
    )
    for phase, starts in GROUPS.items():
        for key, sums in sorted(aggregate(starts).items()):
            print(
                phase,
                *key,
                *(f"{x:.9f}" if isinstance(x, float) else x for x in sums.result()),
                sep="\t",
            )
