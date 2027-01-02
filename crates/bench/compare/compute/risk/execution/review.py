# usage: python3 -BS review.py --records DIR
"""Require the complete archive and recompute the tables and timing checks."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import clockwork
import collect
import quality
import study

COSTS = "panel band cap draws calibration probes search discarded lost_goals lost_falls launches failures collect_ns trace_ns primitive_ns suffix_ns rules_ns score_ns csv_sha256"


def archive(folder):
    expected = {"execution.tsv"}
    for panel in (*study.SELECT, *study.BLIND):
        expected.update((f"{panel}.csv.xz", f"{panel}.time.tsv"))
    study.require(
        {p.name for p in folder.iterdir()} == expected, "missing or extra record"
    )
    return "".join(
        f"{study.digest(folder / name)}  {name}\n" for name in sorted(expected)
    )


def review(folder, work, repeat=False, export=None):
    manifest = archive(folder)
    study.inventory()
    if not (repeat or export):
        study.require(
            manifest == (study.HERE / "records.sha256").read_text(), "changed records"
        )
    seeds = study.keys(
        study.HERE / "seeds.tsv", (*study.SELECT, *study.BLIND, "execution")
    )
    selected, charges = collect.selection(folder, work, seeds)
    data, other = study.replay(folder, work, study.BLIND, seeds, selected)
    expenses = study.table([COSTS.split(), *charges, *other])
    print("Replayed all probes, fits, and quality scores.", flush=True)
    inputs = work / "jobs"
    with inputs.open("w") as output:
        output.writelines(clockwork.jobs(data, selected, seeds["execution"]))
    summaries = clockwork.replay(
        clockwork.build(work), inputs, folder / "execution.tsv"
    )
    print("Verified the measured trajectories and balanced timing blocks.", flush=True)
    summaries.update(quality.summarize(data, selected, work))
    summaries.update({"costs.tsv": expenses, "records.sha256": manifest})
    for name, text in summaries.items():
        if export:
            export.mkdir(parents=True, exist_ok=True)
            with (export / name).open("x") as f:
                f.write(text)
            continue
        if repeat and name in ("records.sha256", "times.tsv", "paired.tsv"):
            continue
        expected = (study.HERE / name).read_text()
        if repeat and name == "costs.tsv":

            def deterministic(s):
                return [
                    row.split("\t")[:12] + row.split("\t")[-1:]
                    for row in s.splitlines()
                ]

            text, expected = map(deterministic, (text, expected))
        study.require(text == expected, f"different {name}")
    print("Reconstructed policy and dispatch results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--repeat",
        action="store_true",
        help="compare deterministic results after fresh collection",
    )
    action.add_argument(
        "--export", type=Path, help="write new summaries after full replay"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        review(args.records, Path(tmp), args.repeat, args.export)
