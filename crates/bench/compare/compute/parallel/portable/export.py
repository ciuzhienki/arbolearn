"""Rebuild the registered menu tables in a temporary directory."""

import argparse
from pathlib import Path

import study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    study.c.checked(study.HERE / "source.sha256", study.sources())
    tables = study.audit(args.records)
    # The public probe is an input to the registration.
    tables["probe.tsv"] = (study.HERE / "probe.tsv").read_bytes()
    args.out.mkdir()
    for name, data in tables.items():
        with (args.out / name).open("xb") as stream:
            stream.write(data)


if __name__ == "__main__":
    main()
