"""Post hoc diagnosis of policies that lost mean return to Guard."""

import statistics
from collections import Counter

from review import filters, panels


def losses():
    cases = {rule: [] for rule in ("escape", "variation", "fall")}
    pilots = {}
    for _, h, p, count, menu, _, cap, rows in panels(False):
        pilots[h, p] = count
        for rule, records in cases.items():
            for i, (a, b) in enumerate(zip(rows[rule], rows["guard"], strict=True)):
                filters.base.require(
                    a.commands[:36] == b.commands[:36], "change outside reset"
                )
                delta = a.scores[0] - b.scores[0]
                if delta >= -1e-8:
                    continue
                filters.base.require(
                    cap == 96 and (b.commands[36], a.commands[36]) == ("3", "0"),
                    "unexpected switch or cap",
                )
                filters.base.require(
                    rows["fall"][i] == b, "Fall did not block the switch"
                )
                records.append((delta, h, p, menu, i, a.scores[5] - b.scores[5]))
    return cases, Counter(pilots.values())


if __name__ == "__main__":
    groups, counts = losses()
    print(f"Calibrations at 197 and 198 disagreements\t{counts[197]}\t{counts[198]}")
    print(
        "rule\tlosses\thistories\tseeds\treset_fall_change_pp\tworst_change\thistory\tlaw\tmenu\toffset"
    )
    for name, rows in groups.items():
        if not rows:
            print(name, 0, 0, 0, *(["NA"] * 6), sep="\t")
            continue
        histories = {r[1] for r in rows}
        seeds = {(r[1], r[4]) for r in rows}
        change = statistics.fmean(r[5] for r in rows) * 100
        worst, h, p, menu, i, _ = min(rows)
        print(
            name,
            len(rows),
            len(histories),
            len(seeds),
            f"{change:.4f}",
            f"{worst:.6f}",
            h,
            p,
            menu,
            i,
            sep="\t",
        )
