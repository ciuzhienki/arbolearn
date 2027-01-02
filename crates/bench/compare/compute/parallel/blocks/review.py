"""Check a complete collection without CUDA. An absent group is an error."""

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path


def render(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: format(v, ".10g") if isinstance(v, float) else v
                for k, v in row.items()
            }
        )
    return output.getvalue().encode()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument(
        "--output", type=Path, help="write new tables, leaving the original untouched"
    )
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here / "kernel"))
    import cost
    import decisions
    from ledger import Ledger
    from plan import require

    path = args.records
    require(
        {p.name for p in path.iterdir()}
        == {"timing.jsonl", "quality.tsv.gz", "telemetry.csv"},
        "incomplete collection",
    )
    runs = Ledger().parse(path / "timing.jsonl")
    groups = decisions.quality(path / "quality.tsv.gz", runs.audits)
    tables = cost.tables(runs, path / "telemetry.csv") | decisions.tables(groups)
    if args.output:
        args.output.mkdir()
    else:
        expected = {f"{k}.tsv" for k in tables}
        require(
            {p.name for p in (here / "tables").iterdir()} == expected, "summary list"
        )
    for name, rows in tables.items():
        data = render(rows)
        suffix = name + ".tsv"
        if args.output:
            (args.output / suffix).write_bytes(data)
        else:
            require((here / "tables" / suffix).read_bytes() == data, suffix)
        print(suffix, len(rows), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
