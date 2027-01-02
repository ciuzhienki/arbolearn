"""Rebuild all particle tables from a single registered archive."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import review

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    options = cli.parse_args()
    here = Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "tables"
        review.main([str(options.records), str(out), "--replay"])
        for table in ("costs", "paired", "stages", "summary", "tuning"):
            name = table + ".tsv"
            if (here / name).read_bytes() != (out / name).read_bytes():
                raise ValueError(f"changed table: {name}")
    print("Verified five tables, including the complete particle replay.")
