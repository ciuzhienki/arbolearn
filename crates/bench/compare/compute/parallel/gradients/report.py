"""Select validation steps and rebuild the paired tables for the frozen panels."""

import argparse
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from statistics import fmean, stdev

from collect import GROUPS, HERE
from records import reveal
from simulate import (
    BLOCKS,
    CONTROLS,
    GAINS,
    METHODS,
    SCALE,
    STEPS,
    WIDTH,
    cert,
    summarize,
)
from study import load

# isort: split
from positions import expect

ORDER = (CONTROLS[0], *METHODS, *CONTROLS[1:])
PHASES = ("early", "middle", "late")


def number(x):
    return format(x, ".10g") if isinstance(x, float) else str(x)


def table(rows):
    header = list(rows[0])
    expect(all(list(row) == header for row in rows), "table fields")
    lines = ["\t".join(header)]
    lines.extend("\t".join(map(number, row.values())) for row in rows)
    return "\n".join(lines) + "\n"


def tune(rows):
    expect(all(row["id"][0] == "validation" for row in rows), "selection leakage")
    rates, settings = {}, []
    for method in ORDER:
        scores = {
            name: fmean(r["methods"][method][name] for r in rows) for name in GAINS
        }
        best = max(scores, key=scores.get)
        rates[method] = GAINS.index(best)
        settings.append(dict(method=method, step=STEPS[rates[method]], **scores))
    return rates, table(settings)


def budget(rows):
    return F(sum(r["price"] for r in rows), SCALE * len(rows))


def bound(rows):
    groups = [(r["scores"], r["lower"]) for r in rows]
    return cert.pooled_lower_bound(groups, budget(rows))


def directed(value, upper=False):
    grid = 10**12
    z = math.ceil(value * grid) if upper else math.floor(value * grid)
    return f"{z // grid}.{z % grid:012d}"


def matrix(panel, phase, rows, rates, tables):
    common = {"panel": panel, "phase": phase}

    def mean(field):
        return fmean(r[field] for r in rows)

    pooled = bound(rows)
    charge = budget(rows)
    tables["panels"].append(
        dict(
            **common,
            roots=len(rows),
            actions=mean("actions"),
            budget_up=directed(charge, True),
            queries=mean("queries"),
            tickets=mean("tickets"),
            max_list=max(r["longest"] for r in rows),
            over64=sum(r["fallback"] for r in rows),
            packets=len(rows) * BLOCKS * WIDTH,
            winner_exact=mean("sample"),
            ticket_exact=mean("ticket"),
            full_or_prior=mean("mixed"),
            separate_down=directed(sum(F(r["floor"]) for r in rows) / len(rows)),
            pooled_down=directed(pooled),
        )
    )
    for method in ORDER:
        metrics = summarize([r["methods"][method] for r in rows])
        cost = {"prior": 0, "dense": mean("actions"), "prefix": float(charge)}.get(
            method, mean("queries")
        )
        step = rates[method]
        tables["matrix"].append(
            dict(
                **common,
                method=method,
                successors=cost,
                policy=metrics["policy"],
                backup=metrics["backup"],
                gain_unit=metrics["gain3"],
                step=STEPS[step],
                gain=metrics[GAINS[step]],
                negative=metrics["negative"],
                outside=metrics["outside"],
                min_y=metrics["min_y"],
                min_v=metrics["min_v"],
                max_v=metrics["max_v"],
                worst_policy=metrics["worst_policy"],
                worst_backup=metrics["worst_backup"],
            )
        )
    return pooled


def contrasts(panel, rows, rates, pooled):
    cols = list(zip(*(r["blocks"] for r in rows), strict=True))
    expect(len(cols) == BLOCKS, "independent blocks")
    i = 3 + rates["signed"]
    samples = {
        "pooled_minus_signed": [
            cert.float_down(pooled) - fmean(x[0] for x in b) for b in cols
        ],
        "ticket_minus_signed_backup": [fmean(x[2] - x[1] for x in b) for b in cols],
        "signed_gain": [fmean(x[i] for x in b) for b in cols],
    }
    output = []
    for name, values in samples.items():
        mean = fmean(values)
        se = stdev(values) / math.sqrt(len(values))
        low = mean - 2.5 * se
        output.append(
            {
                "panel": panel,
                "contrast": name,
                "estimate": mean,
                "mc_se": se,
                "lower": low,
                "passed": int(low > 0),
            }
        )
    return output


def paired(panel, rows, rates):
    """Average within a history first. Each contrast is favorable when positive."""
    by_game = defaultdict(lambda: defaultdict(list))
    for row in rows:
        group, _, game = row["id"]
        stats = by_game[group, game]
        methods = row["methods"]
        candidate = methods["signed"]
        stats["separate_minus_policy"].append(row["floor"] - candidate["policy"])
        gain = candidate[GAINS[rates["signed"]]]
        stats["gain"].append(gain)
        for baseline in ("ticket", "ordered", "prefix", "fill", "dense"):
            values = methods[baseline]
            for metric in ("policy", "backup"):
                stats[metric + "_vs_" + baseline].append(
                    values[metric] - candidate[metric]
                )
            stats["gain_vs_" + baseline].append(gain - values[GAINS[rates[baseline]]])
    expect(
        len(by_game) == 32
        and all(len(v) == 3 for d in by_game.values() for v in d.values()),
        "history count",
    )
    out = []
    for name in next(iter(by_game.values())):
        vals = [fmean(game[name]) for game in by_game.values()]
        mean = fmean(vals)
        half = 2.04 * stdev(vals) / math.sqrt(32)
        out.append(
            {
                "panel": panel,
                "contrast": name,
                "mean": mean,
                "low": mean - half,
                "high": mean + half,
                "wins": sum(v > 0 for v in vals),
                "losses": sum(v < 0 for v in vals),
                "worst": min(vals),
            }
        )
    return out


def reports(keys, validation, blind):
    tables = defaultdict(list)
    rows = {}
    for g in GROUPS:
        rows[g], summary = load(validation if g == "validation" else blind, g, keys[g])
        tables["service"].append(summary)
    rates, settings = tune(rows["validation"])
    expect(
        (HERE / "settings.tsv").read_text(encoding="ascii") == settings,
        "changed validation step",
    )
    seen = set()
    for panel, group in (
        ("validation", GROUPS[:1]),
        ("a", GROUPS[1:3]),
        ("b", GROUPS[3:]),
    ):
        all_rows = [r for g in group for r in rows[g]]
        for r in all_rows:
            expect(r["history"] not in seen, "repeated history")
            seen.add(r["history"])
        pooled = matrix(panel, "all", all_rows, rates, tables)
        for h, phase in enumerate(PHASES):
            matrix(
                panel, phase, [r for r in all_rows if r["id"][1] == h], rates, tables
            )
        if panel != "validation":
            tables["checks"].extend(contrasts(panel, all_rows, rates, pooled))
            tables["games"].extend(paired(panel, all_rows, rates))
    return {name + ".tsv": table(data) for name, data in tables.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--validation", type=Path, required=True)
    cli.add_argument("--blind", type=Path)
    cli.add_argument(
        "--select",
        type=Path,
        help="private validation key before opening either blind panel",
    )
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.select:
        rows, _ = load(args.validation, "validation", args.select.read_bytes())
        print(tune(rows)[1], end="")
    else:
        values = reports(reveal(), args.validation, args.blind or args.validation)
        if args.output:
            args.output.mkdir(parents=True)
        for name, content in values.items():
            if args.output:
                (args.output / name).write_text(content, encoding="ascii")
            else:
                expect(
                    (HERE / "tables" / name).read_text(encoding="ascii") == content,
                    "table mismatch " + name,
                )
        print(values["checks.tsv"], end="")
