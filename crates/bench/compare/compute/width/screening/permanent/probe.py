"""Emit the public-API coverage probe or read its complete development table."""
# usage: python3 -BS probe.py [records]

from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
FAMILIES = "lake stock cycle ties outlier storage shuffled thin offset variable queue overhaul narrow sparse".split()


def source():
    original = (HERE.parent / "default/clock.rs").read_text()
    header = original.split("models!(meter,")[0]
    print("#![allow(dead_code, unused_imports, unused_macros)]")
    print(header)
    print((HERE / "probe.rs").read_text())


def analyze(path):
    records = defaultdict(dict)
    for line in path.read_text().splitlines():
        (
            seed,
            name,
            steps,
            n,
            actions,
            edges,
            best,
            t,
            mode,
            solved,
            saved,
            count,
            fresh,
            span,
            gap,
        ) = line.split()
        key = name, int(seed), int(mode)
        steps, t, total, count, fresh, saved, actions = map(
            int, (steps, t, edges, count, fresh, saved, actions)
        )
        if (
            t in records[key]
            or t >= steps
            or not 0 <= int(solved) <= int(n)
            or not 0 <= fresh <= count <= total
        ):
            raise ValueError("invalid work")
        records[key][t] = (steps, total, count, fresh, saved, actions, int(best))
    if len(records) != len(FAMILIES) * 16:
        raise ValueError("missing cases")
    print(
        "case\tglobal\tclasses\tpartition_gain\tlater_edges\tlater_actions\tfinal_loser_fraction"
    )
    for name in FAMILIES:
        uses = []
        for seed in range(1, 9):
            total = []
            for mode in range(2):
                data = records[name, seed, mode]
                end, terms, *_, best = data[10]
                if set(data) != {a for a in (10, 20, 40, 80) if a < end}:
                    raise ValueError("anchors")
                first = 0
                fractions = []
                actions = 0
                prev = 0
                for t, (steps, edges, count, fresh, saved, m, _) in sorted(
                    data.items()
                ):
                    if t == 10:
                        first = fresh * (end - t) / ((end + 1) * terms)
                    fractions.append(fresh * (end - t) / ((end + 1) * edges))
                    if t > 10:
                        actions += (saved - prev) * (end - t) / ((end + 1) * m)
                    prev = saved
                total.append(sum(fractions))
            uses.append(
                [*total, total[1] - total[0], total[1] - first, actions, best / terms]
            )
        print(name, *(f"{median(v):.6f}" for v in zip(*uses, strict=True)), sep="\t")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        source()
    else:
        analyze(Path(sys.argv[1]))
