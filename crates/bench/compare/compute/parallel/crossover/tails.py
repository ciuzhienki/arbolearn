"""Check pooled timing reversals after applying the registered comparison."""

import argparse
import gzip
from collections import Counter
from fractions import Fraction
from pathlib import Path

import panels as p
import results as r


def inspect(folder):
    p.checked(p.HERE / "records.sha256", p.listing(folder, folder.iterdir()))
    jobs = p.cells(p.load(p.HERE / "reveals.json"))
    outcomes = {}
    for job, requests in jobs.items():
        raw = gzip.decompress((folder / ("-".join(job) + ".txt.gz")).read_bytes())
        outcomes[job] = r.parse(*job[:2], requests, raw)

    noise = Counter()
    forward = []
    reverse = []
    stress = []
    for family in p.FAMILIES:
        for case in p.configurations(family):
            data = r.observations(
                {
                    (panel, arm): rows[case]
                    for (kind, panel, arm), rows in outcomes.items()
                    if kind == family
                }
            )
            intervals = {k: r.bounds(series, k in "PEH") for k, series in data.items()}
            for key in "UV":
                for name, block in zip(p.PANELS, data[key], strict=True):
                    noise[name] += sum(abs(s - 1) > Fraction(1, 20) for s in block)
            if r.checks(case, intervals)[9]:
                for out, key in ((forward, "F"), (reverse, "R"), (stress, "H")):
                    out.extend(x for row in data[key] for x in row)
    print("Control blocks outside five percent", sum(noise.values()), dict(noise))
    for name, series in (("Forward", forward), ("Reverse", reverse)):
        print(name, len(series), sum(x > 1 for x in series), float(max(series)))
    print("Stress", len(stress), sum(x > 1 for x in stress))
    return (
        sum(noise.values()),
        noise["c"],
        len(forward),
        sum(x > 1 for x in forward),
        sum(x > 1 for x in reverse),
        sum(x > 1 for x in stress),
        sum(x > Fraction(21, 20) ** 2 for x in stress),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", required=True, type=Path)
    p.require(
        inspect(cli.parse_args().records) == (83, 56, 960, 2, 2, 8, 6),
        "unexpected reversal count",
    )
