"""Verify the public CUDA window and its restored step against archived Burn values."""

import argparse
import gzip
import hashlib
import sys
from pathlib import Path
from statistics import fmean

from prepare import HERE, check_sources

REFERENCE = HERE.parent / "jax"
sys.path.insert(0, str(REFERENCE))
from agreement import (
    CASES,
    FIELDS,
    STEPS,
    align,
    finite,
    line,
    pack,
    require,
    restore,
    review,
    sha,
    sizes,
)

# SHA-256 fingerprints of the original experiment and the independent replay.
ARCHIVE = "7e5e4cbf79747e29a46bdd51f4a9a9c28c3a296ab27a205add65bae1c8fedc6d"
REPORTS = {
    # Separate validation, then validation inside the optimizer.
    "af8acb991ebdb4531785f5cf725ff78f43f77577c149cb7eab86b28952d39a26": "3dc8adea53957b4d0ebba0056fb37c8ce32f3f3ced30d0b6bb28016dab11dc62",
    "8b287910c7f13463077abb6a3c5792fd37d3b2388ea8b990f75b372f47916359": "41416022eca6a8bdae721f33c94c428cadb36377d5143527dbab25922822b621",
}
OBSERVED = "31c09bc615ac63dd37c28be6fb17ac971f44f0b1c6ede883454b6a5b9fdce90f"


def reference():
    data = gzip.decompress((REFERENCE / review.ARCHIVE).read_bytes())
    require(sha(data) == ARCHIVE, "changed reference archive")
    versions = (REFERENCE / "versions.txt").read_bytes()
    return restore(data, versions), versions


def observed(case, losses, checks):
    require(len(losses) == STEPS[-1], "wrong loss count")
    previous = 0
    for step, row in zip(STEPS, checks, strict=True):
        clock = row["clock"]
        quality = row["quality"]
        require(
            type(row["step"]) is int
            and row["step"] == step
            and (
                type(clock) is int and clock == step
                if step < STEPS[-1]
                else clock is None
            )
            and finite(quality),
            f"wrong step, clock or quality at {step}",
        )
        fields = {"losses": sha(pack(losses[previous:step], step - previous))}
        for name, size in sizes(case).items():
            values = row[name]
            if name == "moments":
                values = align(values, CASES[case])
            fields[name] = sha(pack(values, size))
        yield [step, clock, quality, *(fields[k] for k in FIELDS)]
        previous = step


def expected(pair):
    for row in pair["checks"]:
        step = row["step"]
        clock = None if step == STEPS[-1] else step
        yield [step, clock, row["quality"][0], *(row[k]["digests"][0] for k in FIELDS)]


def match(pair, losses, checks):
    case = pair["trial"]["case"]
    seed = pair["trial"]["seed"]
    names = ("step", "clock", "quality", *FIELDS)
    for left, right in zip(observed(case, losses, checks), expected(pair), strict=True):
        for field, a, b in zip(names, left, right, strict=True):
            require(a == b, f"{case}-{seed} step {right[0]}: different {field}")
        yield left


def provenance(raw, versions, worker):
    identity = (raw / "worker.sha256").read_text().strip()
    if worker is None:
        require(identity in REPORTS, "unknown worker")
    else:
        with worker.open("rb") as stream:
            identity = hashlib.file_digest(stream, "sha256").hexdigest()
    require((raw / "worker.sha256").read_text() == identity + "\n", "wrong worker")
    # The original run's versions were checked separately on the same A16.
    info = raw / "versions.txt"
    if worker is not None or info.exists():
        require(info.read_bytes() == versions, "different versions")
    return identity


def verify(raw=None, worker=None):
    check_sources()
    cases, versions = reference()
    pairs = {
        f"{case}-{p['trial']['seed']}-window.json": p
        for case, trials in cases.items()
        for p in trials
    }
    if raw is not None:
        identity = provenance(raw, versions, worker)
        require({p.name for p in raw.glob("*.json")} == pairs.keys(), "wrong coverage")
    evidence = hashlib.sha256()
    reports = {}
    for name, pair in pairs.items():
        trial = pair["trial"]
        if raw is None:
            rows = expected(pair)
        else:
            run, (losses,), (checks,) = review.read_pair(raw, trial, ("window",))
            reports[name] = bytes.fromhex(run["window"]["sha256"])
            rows = match(pair, losses, checks)
        for row in rows:
            evidence.update(line((trial["case"], trial["seed"], *row)))
    require(evidence.hexdigest() == OBSERVED, "changed observations")
    if raw is not None and worker is None:
        digest = sha(b"".join(reports[k] for k in sorted(reports)))
        require(digest == REPORTS[identity], "changed original reports")
    return cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="directory with all 36 worker reports")
    cli.add_argument(
        "--worker", type=Path, help="verify a fresh run with this executable"
    )
    args = cli.parse_args()
    if args.worker and not args.raw:
        cli.error("--worker requires --raw")
    results = verify(args.raw, args.worker)
    print("Raw reports verified" if args.raw else "Reference matches recorded digest")
    for case, pairs in results.items():
        score = fmean(p["checks"][-1]["quality"][0] for p in pairs)
        print(case, len(pairs), f"{score:.6f}")
