"""Read both test panels together. Replay ignores new clocks, never old failures."""

import argparse
from pathlib import Path

from analyze import read, tables
from capture import generate
from experiment import HERE, PANELS, check, keyset, verify_sources
from receipts import compare_replay


def publish(products, output):
    if output:
        output.mkdir(parents=True, exist_ok=False)
    else:
        found = {x.name for x in (HERE / "tables").iterdir()}
        check(found == set(products), "wrong set of tables")
    for name, text in products.items():
        if output:
            with (output / name).open("xb") as f:
                f.write(text.encode("ascii"))
        else:
            path = HERE / "tables" / name
            check(path.read_bytes() == text.encode("ascii"), f"changed table {name}")


def main(args):
    verify_sources()
    heads, jobs, blocks = read(args.records)
    products = tables(jobs, blocks)
    if args.replay:
        root = args.records.resolve().parents[1]
        _, hashes, fresh = generate(
            args.boards or root / "conditioning/records",
            args.weights or root / "neural/records/stations.f32",
            keyset(),
            PANELS,
            pin=False,
        )
        for panel, head in heads.items():
            check(hashes[panel] == head["boards"], "legal menus changed")
        compare_replay(jobs, fresh)
        print("Replayed every non-clock column on", len(fresh), "jobs")
    publish(products, args.output)
    print("Verified", len(jobs), "jobs and", len(products), "tables")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--records", type=Path, required=True)
    cmd.add_argument(
        "--replay",
        action="store_true",
        help="rerun every job with the frozen model and boards",
    )
    cmd.add_argument("--boards", type=Path)
    cmd.add_argument("--weights", type=Path)
    mode = cmd.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--output", type=Path)
    main(cmd.parse_args())
