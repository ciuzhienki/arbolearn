"""Enumerate the registered score pairs and reproduce the compact tables."""

# usage: python3 -BS report.py [--check] [--out NEW_DIRECTORY]

import argparse
import csv
import io
from pathlib import Path

import analysis as a
import visits as v
from witness import three

HERE = Path(__file__).resolve().parent


def fields(entry):
    return {k.removesuffix("_"): x for k, x in entry._asdict().items()}


def render(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: format(x, ".12g") if isinstance(x, float) else x
                for k, x in row.items()
            }
        )
    return buffer.getvalue().encode()


def decision(group, means, cases):
    best = min(a.RULES[1:], key=lambda m: means[m].error)
    delta = means[best].error - means["Slope"].error

    def change(entry, field):
        return getattr(entry["Slope"], field) - getattr(entry["Tuned"], field)

    def worst(field):
        (p, case), entry = max(cases.items(), key=lambda pair: change(pair[1], field))
        return {
            field + "_losses": sum(
                change(pair, field) > 1e-12 for pair in cases.values()
            ),
            field + "_worst": change(entry, field),
            field + "_prior": p,
            field + "_case": case,
        }

    return {
        **group,
        "reference": best,
        "reference_mse": means[best].error,
        "slope_mse": means["Slope"].error,
        "signal": int(delta > 1e-12),
        "regret_delta": change(means, "regret"),
        **worst("error"),
        **worst("regret"),
    }


def run():
    groups = []
    decisions = []
    cases = []
    full = []
    for t in a.PENALTIES:
        data = {}
        for p in a.PRIORS:
            for key, rows, ideal in a.experiment(p, t):
                if key in data or tuple(rows) != a.RULES:
                    raise ValueError("duplicate case or missing method")
                data[key] = (rows, ideal)
        for budget in a.BUDGETS:
            group = {"budget": budget, "penalty": t}
            results = {}
            for prior in a.PRIORS:
                for name, (x, y) in a.CASES.items():
                    rows, ideal = data[budget, t, prior, name]
                    results[prior, name] = rows
                    task = {**group, "prior": prior, "case": name}
                    truth = v.policy(x / 16, y / 16, prior, t)
                    for rule, entry in rows.items():
                        full.append({**task, "method": rule, **fields(entry)})
                    slope = rows["Slope"]
                    cases.append(
                        {
                            **task,
                            "value": truth.value,
                            "mass": truth.mass,
                            "gradient": truth.slope,
                            "tuned_n": rows["Tuned"].first_count,
                            **{m.lower() + "_mse": q.error for m, q in rows.items()},
                            "slope_redraw": slope.redraw,
                            "slope_bias": slope.bias,
                            "redraw_bias": slope.redraw_bias,
                            "slope_regret": slope.regret,
                            "tuned_regret": rows["Tuned"].regret,
                            **fields(ideal),
                        }
                    )
            means = {m: a.combine(r[m] for r in results.values()) for m in a.RULES}
            groups.extend({**group, "method": m, **fields(r)} for m, r in means.items())
            decisions.append(decision(group, means, results))
    return {
        "decisions.tsv": render(decisions),
        "summary.tsv": render(groups),
        "cases.tsv": render(cases),
        "details.tsv": render(full),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.out:
        args.out.mkdir()
    tables = run()
    for name, content in tables.items():
        if args.out:
            (args.out / name).write_bytes(content)
        if (
            args.check
            and name != "details.tsv"
            and content != (HERE / name).read_bytes()
        ):
            raise ValueError(f"study table changed: {name}")
    print(tables["decisions.tsv"].decode(), end="")
    for method, (loss, _) in three().items():
        print("Three actions", method, format(loss, ".12g"), sep="\t")


if __name__ == "__main__":
    main()
