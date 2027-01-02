"""Read both projection-height treatments and compare every predicted output."""
# usage: python3 -B intervened.py DEST REFERENCE [--worker PROGRAM]

import argparse
import os
import struct
from collections import Counter
from pathlib import Path

from independent import require, values
from projected import load, save


def loss_step(one, other):
    left = one["fit"]["losses"]
    right = other["fit"]["losses"]
    require(
        len(left) == len(right) == one["header"]["problem"]["spec"]["steps"], "losses"
    )
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        if struct.pack("!f", a) != struct.pack("!f", b):
            return i
    return None


def check(dest, ref, jobs):
    counts = Counter()
    for _, tag, spec, _ in jobs:
        controls = []
        references = []
        for t, arm in [("short", "base"), ("tall", "candidate")]:
            root = dest / t
            log = (root / f"{tag}.err").read_text().splitlines()
            probes = [s for s in log if s.startswith("control ")]
            require(probes == [f"control {t} {spec['steps']}"], "wrong intervention")
            controls.append(load(root / f"{tag}.json.gz"))
            references.append(load(ref / f"{tag}-{arm}.json.gz"))
            for r in (controls[-1], references[-1]):
                require(r["header"]["problem"]["spec"] == spec, "job mismatch")
        sa, sb = map(values, controls)
        a, b = map(values, references)
        lost = loss_step(*references)
        seen = loss_step(*controls)
        counts["pairs"] += 1
        counts["words_per_arm"] += a[0]
        counts["changed_reference"] += a != b
        counts["changed_treatment"] += sa != sb
        counts["short_errors"] += sa != a
        counts["tall_errors"] += sb != b
        counts["first_step_errors"] += lost != seen
        print(tag, spec["task"], spec["steps"], a != b, lost, seen, sa == a, sb == b)
    print(dict(counts))
    require(
        not any(v for k, v in counts.items() if k.endswith("_errors")), "prediction"
    )


if __name__ == "__main__":
    from collect import grid

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("--worker", type=Path)
    opts = cli.parse_args()
    jobs = [
        job
        for job in grid("development")
        if job[2]["sync"] == 8 and job[2]["method"] != "returns"
    ]
    require(len(jobs) == 18, "development design")
    if opts.worker:
        opts.dest.mkdir()
        for control in ("short", "tall"):
            os.environ["PROJECTION_CONTROL"] = control
            save(opts.dest / control, opts.worker, jobs)
    check(opts.dest, opts.reference, jobs)
