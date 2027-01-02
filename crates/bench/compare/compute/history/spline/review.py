# usage: python3 -BS review.py
"""Verify both output tables from the frozen laws without writing to the checkout."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

from certificate import calculate
from screen import LAWS, LENGTHS, WIDTHS, panel

HERE = Path(__file__).resolve().parent


def line(fields):
    return (
        "\t".join(f"{x:.12f}" if isinstance(x, float) else str(x) for x in fields)
        + "\n"
    )


def verify(lock, *files):
    expected = "".join(
        f"{sha256((HERE / f).read_bytes()).hexdigest()}  {f}\n" for f in files
    )
    if (HERE / lock).read_text("ascii") != expected:
        raise ValueError(f"{lock} does not match {files}")


def check(name, text):
    if (HERE / name).read_bytes() != text.encode("ascii"):
        raise ValueError(f"{name} differs from the recomputed values")
    print(f"{name} matches ({len(text.splitlines()) - 1} rows).")


def review():
    verify("protocol.sha256", "protocol.md")
    verify("output.sha256", "matrix.tsv", "limits.tsv")
    rows = []
    limits = ["law\tH\tB\tV\tU\tA\tD\tcertified_from\tbeats_all_below\n"]
    for law in LAWS:
        for h in WIDTHS:
            cert = calculate(law, h)
            limits.append(line(cert))
            _, _, bias, drift, raw, a, d, _, _ = cert
            for row in panel(law, h, LENGTHS):
                rows.append(row)
                if row["contract"] == "individual":
                    t = row["batches"]
                    exact = {
                        "project": bias + drift / t,
                        "all": raw / t,
                        "bound": (a * (1 - F(1, t)) ** 2 + d / t) / 8,
                    }
                    for key, value in exact.items():
                        if abs(F(f"{row[key]:.12f}") - value) > F(1, 10**11):
                            raise ValueError((law, h, t, key))
    check("matrix.tsv", line(rows[0]) + "".join(line(r.values()) for r in rows))
    check("limits.tsv", "".join(limits))
    cases = [
        r
        for r in rows
        if r["contract"] == "individual"
        and r["batches"] == 9
        and r["population"] in ("Smooth", "Skew")
    ]
    print("Primary cells", len(cases))
    for method in ("raw_best", "sort_best", "bound", "grid", "cell", "all"):
        print(method, sum(r["project"] < r[method] - 1e-10 for r in cases))
    print(
        "At least one match to All", any(r["project"] < r["all"] + 1e-10 for r in cases)
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to enable arithmetic checks.")
    review()
