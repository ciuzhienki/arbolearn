"""Reproduce the analytical screen, with optional detail at every stop range."""

import argparse

from feedback import Failure, average, evaluate, gain, select

MODES = (1, 0.95, -1)


def results():
    selections, failures = select()
    by_mode = {}
    for rho in MODES:
        runs = {}
        scores = {}
        for name, key in (*selections, ("Table", "x")):
            rate = selections.get((name, key), (0, 0))[1]
            if (name, rate) not in runs:
                try:
                    runs[name, rate] = evaluate(name, rate, 0.99, rho, diagnostics=True)
                except Failure:
                    runs[name, rate] = None
            trajectory = runs[name, rate]
            scores[name + key] = trajectory[key] if trajectory else None
        by_mode[rho] = scores
    return selections, failures, by_mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", action="store_true")
    args = parser.parse_args()
    selections, failures, by_mode = results()
    print("Development", "policy rate excluded mse")
    for (name, key), (mse, rate) in selections.items():
        print(name + key, rate, failures[name], f"{mse:.9g}")
    for rho, scores in by_mode.items():
        print("Mode", rho, "policy cell mse bias2 variance wrong regret")
        for policy, cells in scores.items():
            if cells is None:
                print(policy, "failed")
                continue
            summary = [("primary", average(cells[:3]))]
            if args.cells:
                labels = ["early", "late", "flip", "post", "reset"]
                summary.extend(zip(labels[: len(cells)], cells, strict=True))
            for label, row in summary:
                print(policy, label, *(f"{v:.9g}" for v in row))
        for ref in ("Xx", "Zx", "Yx"):
            check = scores["Cx"] is not None and scores[ref] is not None
            print(
                "C against",
                ref,
                gain(scores["Cx"], scores[ref]) if check else "unavailable",
            )


if __name__ == "__main__":
    main()
