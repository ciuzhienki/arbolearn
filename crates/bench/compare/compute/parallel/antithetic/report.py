"""Reconstruct every exact statistic from the finite rollout laws."""
# usage: report.py (--check | --output DIR)

import argparse
import hashlib
from pathlib import Path

from law import CASES, evaluate

HERE = Path(__file__).resolve().parent
DYNAMIC = ("Linear", "Scale", "Clip")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def source():
    paths = ["check.py", "law.py", "protocol.md", "report.py", "test_antithetic.py"]
    return "".join(
        f"{hashlib.sha256((HERE / name).read_bytes()).hexdigest()}  {name}\n"
        for name in paths
    )


def check(kind, h, target, parts, scores, paid):
    even, odd, linear = parts
    require(
        all(s.bias == 0 for m, s in scores.items() if m != "MeanModel"), "sign bias"
    )
    require(paid == 2 * h * (2**h + 1), "table cost")
    require(0 <= linear <= odd and even >= 0, "orthogonal components")
    v = {m: s.variance for m, s in scores.items()}
    require(v["XDD"] <= v["Independent"], "meeting rule")
    require(
        4 * v["Shared"] == even + odd and 2 * v["SharedPairs"] == even,
        "sign pair variance",
    )
    require(
        8 * h * (v["Projection"] - v["Pilot"]) == odd - 2 * linear,
        "projection variance",
    )
    if kind == "Linear":
        require(v["SharedPairs"] == scores["MeanModel"].bias == 0, "quadratic identity")
    for s in scores.values():
        require(
            0 <= s.ties <= 1
            and 0 <= s.errors <= 1
            and s.regret == s.errors * abs(target),
            "probability",
        )


def candidates(rows):
    controls = ("Independent", "XDD", "Shared", "SeparatePairs", "Pilot", "SharedPairs")
    for name in ("SharedPairs", "Projection"):
        ref = controls if name == "Projection" else controls[:-1]
        decisions = []
        for rule in ("regret", "regret_one", "regret_fair"):
            means, wins, reversals = [], 0, 0
            for h in (2, 3):
                risks = [
                    {m: getattr(v, rule) for m, v in rows[k, h].items()}
                    for k in DYNAMIC
                ]
                avg = [sum(r[m] for r in risks) / 3 for m in (name, *controls)]
                means.append((h, *avg))
                wins += sum(r[name] < min(r[m] for m in ref) for r in risks[1:])
                reversals += sum(r[name] > r["Pilot"] for r in risks)
            passed = (
                wins > 0
                and all(z[1] <= min(z[2:]) for z in means)
                and (name != "Projection" or not reversals)
            )
            for part in means:
                decisions.append((name, rule, *part, wins, reversals, int(passed)))
        for row in decisions:
            yield (*row, int(all(x[-1] for x in decisions)))


def table(columns, rows):
    keys = columns.split()
    out = ["\t".join(keys)]
    for row in rows:
        require(len(row) == len(keys), "column count")
        out.append("\t".join(str(v) for v in row))
    return "\n".join(out) + "\n"


def report():
    require(source() == (HERE / "source.sha256").read_text(), "source lock")
    laws, components, items = {}, [], []
    for kind, h in CASES:
        target, parts, rows, paid = evaluate(kind, h)
        check(kind, h, target, parts, rows, paid)
        laws[kind, h] = rows
        components.append((kind, h, target, *parts, parts[1] - parts[2], paid))
        for method, s in rows.items():
            calls = 2 * h if method == "MeanModel" else 8 * h
            items.append((kind, h, method, calls, calls + 1, *s))
    return {
        "scores.tsv": table(
            "case depth design transitions rows bias variance ties errors regret regret_one regret_fair",
            items,
        ),
        "parts.tsv": table(
            "case depth gap even odd linear higher_odd table_steps", components
        ),
        "gates.tsv": table(
            "design ties depth mean independent xdd shared separate pilot paired wins pilot_losses passes advance",
            candidates(laws),
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", action="store_true")
    args = cli.parse_args()
    files = report()
    if args.check:
        for name, text in files.items():
            require((HERE / name).read_bytes() == text.encode(), name + " differs")
        print("Verified", len(CASES), "finite laws")
    else:
        args.output.mkdir()
        for name, text in files.items():
            (args.output / name).write_bytes(text.encode())
