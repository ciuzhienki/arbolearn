"""Format the two-panel results, work accounts, and paired fit clocks as Markdown."""
# usage: python3 -BS tables.py ROOT

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from effects import require


def row(*values):
    print("| " + " | ".join(map(str, values)) + " |")


def header(label, *columns):
    print()
    row(label, *columns)
    row("---", *["---:"] * len(columns))


def contrasts(data):
    for beta in ("1", "2"):
        print(f"\n## Paired Tests at `β={beta}`")
        header(
            "Test and Panel",
            "First / Second",
            "Margin [Interval]",
            "Mean Gain",
            "Severe",
            "Worst",
            "Tail",
            "Disagree %",
            "Mover Gain",
            "Regret Reduction",
        )
        for tag in data["both"][beta]:
            for panel in ("a", "b"):
                c = data[panel][beta]["contrasts"][tag]
                require(
                    c["kept_games"] == 128 and c["sensitivity"] == c["median"],
                    "overlap",
                )

                def scaled(key, c=c):
                    return f"{1e6 * c[key]:.2f}"

                row(
                    f"`{tag}` {panel}",
                    f"{c['left']} / {c['right']}",
                    f"{scaled('median')} [{scaled('low')}, {scaled('high')}]",
                    scaled("mean"),
                    c["severe"],
                    scaled("worst"),
                    scaled("tail"),
                    f"{100 * c['different']:.3f}",
                    scaled("mover"),
                    scaled("regret"),
                )


def results(data, beta):
    print(f"\n## Held-Out Scores at `β={beta}`")
    header("Method", "KL", "Seed Range", "TV", "Mover", "Regret", "Change %", "Best %")
    for name, first in data["a"][beta]["models"].items():
        second = data["b"][beta]["models"][name]

        def both(field, scale=1, first=first, second=second):
            return " / ".join(f"{r[field] * scale:.5g}" for r in (first, second))

        spread = " / ".join(
            f"{min(r['seeds']) * 1e3:.4g}--{max(r['seeds']) * 1e3:.4g}"
            for r in (first, second)
        )
        row(
            name,
            both("kl", 1000),
            spread,
            both("tv"),
            both("value"),
            both("regret"),
            both("changed", 100),
            both("best", 100),
        )


def charges(base):
    jobs = (base / "fit/jobs").read_text().splitlines()
    costs = (base / "fit/cost").read_text().splitlines()
    work = defaultdict(list)
    for job, cost in zip(jobs, costs, strict=True):
        index, name, beta, rate, _ = job.split()
        number, *fields = map(int, cost.split())
        require(number == int(index) and len(fields) == 10, "job")
        work[beta, name, rate].append(fields[:-1])
    require(len(work) == 56, "methods")
    return work


def costs(base, clocks, beta):
    print(f"\n## Fit Costs at `β={beta}`")
    header(
        "Method",
        "Setting",
        "Roots",
        "Labels",
        "Forward",
        "Backward",
        "Steps",
        "Expired",
        "Wide",
        "Sat.",
        "HW4 (`ms`)",
        "HW1 (`ms`)",
    )
    for (temp, name, rate), samples in charges(base).items():
        if temp != beta:
            continue
        require(len(samples) == 8, "seeds")
        _, n, labels, forward, backward, steps, wide, expired, sat = (
            f"{fmean(column):.1f}" for column in zip(*samples, strict=True)
        )
        times = [host["milliseconds"].get(f"{beta} {name}") for host in clocks]
        for block in times:
            require((block is None) == (name in ("Prior", "Power")), "timing coverage")
            require(block is None or len(block) == 16, "timing pairs")
        setting = "---" if name == "Prior" else f"{float(rate):.6g}"
        row(
            name,
            setting,
            n,
            labels,
            forward,
            backward,
            steps,
            expired,
            wide,
            sat,
            *(f"{median(t):.3f}" if t else "---" for t in times),
        )


def ratios(clocks):
    print("\n## Paired Fit Times")
    header("CPU", "`β` and Ratio", "Median [Interval]", "Worst", "Above 1.1", "Pass")
    for name, host in zip(("HW4", "HW1"), clocks, strict=True):
        for key, values in host["contrasts"].items():
            lo, mid, hi, worst, severe, passed = values
            row(
                name,
                key,
                f"{mid:.4f} [{lo:.4f}, {hi:.4f}]",
                f"{worst:.4f}",
                severe,
                "yes" if passed else "no",
            )


def run(base):
    data = json.loads((base / "results/summary.json").read_text())
    clocks = json.loads((base / "bench-host/both.json").read_text())
    print("# Learner Comparison Tables\n")
    print(
        "Read the [definitions and study limits](results.md) before interpreting these tables. "
        "Paired tests use micro-nats for KL and millionths for mover score and regret. "
        "Severe counts use 128 games per panel. Held-out values follow panel a / panel b. "
        "Held-out KL and the range of seed means use milli-nats. "
        "Fit counters are means over eight fits."
    )
    contrasts(data)
    for beta in ("1", "2"):
        results(data, beta)
    for beta in ("1", "2"):
        costs(base, clocks, beta)
    ratios(clocks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
