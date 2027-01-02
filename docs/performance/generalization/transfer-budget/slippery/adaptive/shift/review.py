"""Compare allocation and transfer within each training history."""

import argparse
from collections import defaultdict

from collect import REPEATS
from paired import Comparison, outcomes, report, totals
from policies import CAPS, MENUS, RULES, panels


def comparisons():
    for name in MENUS:
        for rule in RULES[:3]:
            yield name, name, rule, (name, "all")
    for other in MENUS[:-1]:
        yield "learned", other, "adaptive", ("transfer",)


def collect(data):
    result = defaultdict(Comparison)
    for h, law, menus, choices, source in data:
        regime = "0.55" if h % 2 else "0.90"
        for cap in CAPS:
            conditions = [
                ("all", str(law), str(cap)),
                ("all", str(law), "both"),
                ("all", "all", str(cap)),
                ("all", "all", "both"),
                (regime, "all", "both"),
                (regime, str(law), "both"),
            ]
            sums = {
                (name, rule): totals(choices, menus[name][0], name, cap, rule)
                for name in MENUS
                for rule in RULES
            }

            for name, peer, rule, groups in comparisons():
                wtl = outcomes(
                    [
                        choices[name, i, cap, "adaptive"].scores[0]
                        - choices[peer, i, cap, rule].scores[0]
                        for i in range(REPEATS)
                    ]
                )
                for comparison in groups:
                    for condition in conditions:
                        result[
                            *condition, comparison, rule if name == peer else peer
                        ].add(
                            h,
                            source,
                            int(menus[name] == menus[peer]),
                            sums[name, "adaptive"],
                            sums[peer, rule],
                            wtl,
                        )

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="verify every score by forward propagation"
    )
    args = parser.parse_args()
    rows = collect(panels(args.all))
    report(rows, "adaptive_menu")


if __name__ == "__main__":
    main()
