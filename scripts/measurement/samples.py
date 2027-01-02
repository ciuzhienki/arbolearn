"""Authenticate the exact pre-migration names used by the archived readers."""

from .catalog import (
    CATALOG,
    INPUTS,
    MANIFEST,
    check_references,
    current,
    datasets,
    parse,
    require,
)
from .storage import BLOCK, inspect, missing

LISTING = current(CATALOG) / "samples.sha256"


def read_group(read):
    groups = datasets(read(MANIFEST))
    require(INPUTS in groups, "missing test data in the catalog")
    group = groups[INPUTS]
    check_references([group], read)
    expected = "".join(f"{item['sha256']}  {item['path']}\n" for item in group["files"])
    require(read(LISTING) == expected.encode(), "sample list changed")
    return group


def restore(root, target):
    group = read_group(lambda path: (root / path).read_bytes())
    missing([group])
    inspect(group, target)


def check_public(samples, study, receipt):
    """Match the published Othello files across the two archives."""
    base = "bench/compare/data/"
    expected = {
        item["path"].removeprefix(base): item["sha256"]
        for group in (samples, study)
        for item in group["files"]
        if item["path"].startswith(base) and item["path"] != base + "provenance.json"
    }
    require(
        parse(receipt).get("public_sha256") == expected,
        "Othello public provenance does not match the published files",
    )


def verify_receipt(read):
    """Check nested public digests even when the archive and its members hash correctly."""
    groups = datasets(read(MANIFEST))
    receipt = "bench/compare/data/provenance.json"
    require(
        any(item["path"] == receipt for item in groups[INPUTS]["files"]),
        f"{INPUTS} has no {receipt}",
    )

    def consume(info, stream):
        if info["path"] == receipt:
            check_public(groups[INPUTS], groups["othello"], stream.read(info["bytes"]))
        else:
            while stream.read(BLOCK):
                pass

    inspect(groups[INPUTS], consume=consume)
