# usage: review.py --records DIR [--fresh] [--output DIR]
"""Replay all observations and compare the regenerated reports byte for byte."""

import argparse
import hashlib
from pathlib import Path

import analysis
import study
import verify as v
from plan import require


def audit(folder, salts, fresh=False):
    study.verify_manifest(study.SOURCE, v.ROOT)
    require(folder.is_dir(), "missing record directory")
    require(
        {p.name for p in folder.iterdir()} == study.FILES, "missing or extra records"
    )
    if not fresh:
        study.verify_manifest(v.HERE / "records.sha256", folder, study.FILES)
    signature = hashlib.sha256()
    data, selected = study.source_panels(folder, salts, signature)
    summaries = {
        "selected.tsv": study.selected(
            study.scores(data["dev"]), study.scores(data["validation"])
        ),
    }
    for panel in v.BLIND:
        data[panel] = list(
            v.read(folder / f"{panel}.tsv.gz", panel, salts[panel], selected, signature)
        )
    summaries.update(analysis.tables(data))
    summaries["decisions.sha256"] = signature.hexdigest() + "\n"
    return summaries


def compare(summaries, target, fresh=False):
    filenames = {p.name for p in target.glob("*.tsv")} | {"decisions.sha256"}
    require(filenames == set(summaries), "unexpected or missing result tables")
    for name, text in summaries.items():
        if not fresh or name in {
            "decisions.sha256",
            "selected.tsv",
            "quality.tsv",
            "paired.tsv",
        }:
            require(
                (target / name).read_bytes() == text.encode(), f"mismatch in {name}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="check an independent run whose clocks may differ",
    )
    parser.add_argument(
        "--output", type=Path, help="save new reports in a new directory"
    )
    parser.add_argument("--salts", type=Path, default=v.HERE / "seeds.json")
    args = parser.parse_args()
    result = audit(args.records, v.salts(args.salts), args.fresh)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in result.items():
            (args.output / name).write_bytes(value.encode())
    if not args.output or args.fresh:
        compare(result, v.HERE, args.fresh)
    print("Verified", sum(v.SIZES.values()), "pools and both decision stages.")
    print("Decision digest", result["decisions.sha256"].strip())


if __name__ == "__main__":
    main()
