"""Run each newer reader with the library revision its collector used."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .catalog import CATALOG, relative, require
from .checkout import study_revision, verify_inventory
from .privacy import review_records
from .rounded import READERS


def snapshot(root, copy, name):
    """Restore the exact measured inputs without writing to the shared review tree."""
    files = verify_inventory(root, CATALOG / f"{name}.sha256")
    common = CATALOG / "compute.sha256"
    revised = CATALOG / "description.sha256"
    require({common, revised} <= files, f"{name} is missing shared inventories")
    files.update(verify_inventory(root, common))
    for path in files:
        target = copy / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, target)
    study_revision(copy, files)


def review(root, reader, options, subdir=None, *, also=()):
    """Give each reader a private working directory. Leave its records in place."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        study = reader.parent
        # The risk study already owns the name "minimum". Preserve both measured paths.
        name = "minto" if study.parts[-2:] == ("history", "minimum") else study.name
        snapshot(root, copy, name)
        records = root / study / "records"
        records = review_records(copy / study, records, name)
        if subdir:
            records /= relative(subdir)
        followups = [copy / relative(str(name)) for name in also]
        for path in followups:
            require(path.is_file(), f"missing follow-up reader in snapshot: {path}")
        command = [copy / reader]
        if sys.version_info < (3, 12) and study.name in READERS:
            # Replay exact calibration scores before checking the selected policies.
            expected, _ = READERS[study.name]
            if reader == Path("bench/compare") / expected:
                command = [Path(__file__).with_name("rounded.py"), study.name]
        subprocess.run(
            [sys.executable, "-BS", *command, "--records", records, *options],
            cwd=copy,
            check=True,
        )
        for followup in followups:
            subprocess.run(
                [sys.executable, "-BS", followup, "--records", records],
                cwd=copy,
                check=True,
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subdir", help="select an independent set of runs in the group"
    )
    parser.add_argument(
        "--also",
        type=relative,
        action="append",
        default=[],
        help="run another reader on the same archived data, repeatable",
    )
    parser.add_argument("reader", type=relative)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    review(Path.cwd(), args.reader, args.options, args.subdir, also=args.also)
