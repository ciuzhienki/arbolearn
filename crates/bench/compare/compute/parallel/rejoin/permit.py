"""Reserve one measurement attempt in the controlling checkout."""
# usage: permit.py --stage NAME --records DIR [--fallback REASON]

import argparse
from datetime import UTC, datetime
from pathlib import Path

from audit import ROOT, frozen
from record import STAGES, check_arch, encode, listing, require, selection, sha


def reserve(stage, records, fallback=None):
    seal, lock = frozen()
    previous = None
    if stage == "validation":
        saved, previous = selection(seal)
        require(
            saved["open"]
            and saved["inventory"] == sha(listing(records, records.iterdir())),
            "development inventory mismatch or gate closed",
        )
    arch = "x86_64" if stage == "development" or fallback else "aarch64"
    check_arch(stage, arch, fallback)
    folder = ROOT / "archives" / "lab" / f"rejoin-{seal[:20]}"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    permit = folder / f"{stage}.json"
    data = {
        "stage": stage,
        "arch": arch,
        "fallback": fallback,
        "freeze": seal,
        "selection": previous,
        "worker": lock["workers"][arch],
        "attempt": 1,
        "issued": datetime.now(UTC).isoformat(),
    }
    with permit.open("xb") as out:
        out.write(encode(data))
    return permit


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=tuple(STAGES), required=True)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--fallback")
    print(reserve(**vars(cli.parse_args())))
