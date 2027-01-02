"""Freeze the development choices, then independently verify the finite tables."""

import argparse
import hashlib
from math import fsum
from pathlib import Path

import audit
import components as c

HERE = Path(__file__).resolve().parent
GRID = tuple(f"{a}+{b}" for a, b in c.GRID)
LENGTHS = (1, 2, 3)


def require_hash(name):
    digest, file = (HERE / f"{name}.sha256").read_text().split()
    expected = "protocol.md" if name == "protocol" else "selected.tsv"
    c.require(file == expected, "source name")
    c.require(hashlib.sha256((HERE / file).read_bytes()).hexdigest() == digest, file)


def line(*items):
    return (
        "\t".join(f"{v:.12f}" if isinstance(v, float) else str(v) for v in items) + "\n"
    )


def best(rows):
    cells = list(rows)
    means = {k: fsum(row[k][0] for row in cells) / len(cells) for k in GRID}
    key = max(GRID, key=means.get)
    return key, means[key]


def evaluate(pop):
    results, local = {}, {}
    for b in (0, pop.offset):
        inc, odds = c.draws(pop, b)
        results[b] = dict(audit.policies(pop, b, inc, odds))
        local[b] = dict(audit.diagnostics(pop, b, inc))
    return results, local


def choices(results):
    names = {n: best(group[n] for group in results.values()) for n in LENGTHS}
    names["all"] = best(row for group in results.values() for row in group.values())
    data = line("length", "source_choice", "utility")
    for n, (name, score) in names.items():
        data += line(n, name, score)
    return names, data


def table(name, rows, write):
    path = HERE / f"{name}.tsv"
    data = "".join(rows).encode()
    if write:
        path.write_bytes(data)
    c.require(path.read_bytes() == data, path.name)
    count = len(data.splitlines()) - 1
    print(f"{path.name} matches ({count} rows).")


def summaries(name, data, selected):
    results, local = data
    matrix, risks = [], []
    for n in LENGTHS:
        common, _ = best(group[n] for group in results.values())
        for b, group in results.items():
            winner, _ = best([group[n]])
            for method, scores in group[n].items():
                flags = [int(k == method) for k in (selected[n][0], common, winner)]
                matrix.append(line(name, b, n, method, *flags, *scores))
    for b, group in local.items():
        for m, metrics in group.items():
            risks.append(line(name, b, m, *metrics))
    gains = [
        group[3]["history"][0] - group[3][selected[3][0]][0]
        for group in results.values()
    ]
    past, _, fixed, oracle = [
        fsum(v) / 2 for v in zip(*(x[16] for x in local.values()), strict=True)
    ]
    c.require(fixed > oracle, "opportunity")
    ratio = (fixed - past) / (fixed - oracle)
    mean = fsum(gains) / len(gains)
    decision = line(
        name,
        ratio,
        int(ratio >= 0.25),
        mean,
        min(gains),
        int(mean > 0 and min(gains) >= -0.025),
    )
    return matrix, risks, decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument(
        "--source", action="store_true", help="Write only the source settings."
    )
    flags.add_argument(
        "--write", action="store_true", help="Rebuild tables after verifying settings."
    )
    args = parser.parse_args()
    require_hash("protocol")
    source = evaluate(c.SOURCE)
    selected, data = choices(source[0])
    table("selected", [data], args.source)
    if args.source:
        return
    require_hash("selected")
    matrix = [
        line(
            "population",
            "b",
            "n",
            "rule",
            "source",
            "common",
            "cell",
            "utility",
            "reward",
            "hit",
            "mse",
        )
    ]
    local = [line("population", "b", "m", "history", "cold", "common", "known")]
    decision = [
        line(
            "population",
            "fraction",
            "local_pass",
            "mean_gain",
            "worst_gain",
            "policy_pass",
        )
    ]
    for pop, data in ((c.SOURCE, source), (c.SHIFT, evaluate(c.SHIFT))):
        cells, risks, row = summaries(pop.name, data, selected)
        matrix.extend(cells)
        local.extend(risks)
        decision.append(row)
    table("matrix", matrix, args.write)
    table("local", local, args.write)
    table("decision", decision, args.write)


if __name__ == "__main__":
    main()
