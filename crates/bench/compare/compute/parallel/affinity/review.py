"""Reconstruct the paired experiment with no device, network, or training."""

import argparse
from pathlib import Path

from results import HERE, s, tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    if args.fresh and (not args.out or args.out.resolve() == HERE):
        cli.error("choose a new --out directory for a fresh run")
    data = tables(args.records, args.fresh)
    if args.out:
        args.out.mkdir()
    for name, content in data.items():
        if args.out:
            s.write(args.out / name, content)
        else:
            s.workload.checked(HERE / name, content)
    print(f"Verified {len(data)} tables, four schedules and eight pairs.")


if __name__ == "__main__":
    main()
