"""Check the A16 publication archive against the protocol bytes used at collection."""

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

TIMING = Path("bench/compare/cubecl/optimizer-state/published/labelled/timing")
RESTORED = "af197e3312cb2602982486665620424877e103e7553742ec8b48eaaf89f89aa0"
COLLECTED = "1beb8c230d3798a0c75c10798f52228b09405b47ffdd77d167cf603f4428fc28"


def captured(document):
    # The archived header names the variant without the crates/ path component. No other edit, whitespace change or reflow is admissible.
    link = b"/crates/burn/bench/supervised/fixture.rs"
    if hashlib.sha256(document).hexdigest() != RESTORED or document.count(link) != 1:
        raise ValueError("unexpected restored publication protocol")
    exact = document.replace(link, b"/burn/bench/supervised/fixture.rs")
    if hashlib.sha256(exact).hexdigest() != COLLECTED:
        raise ValueError("unexpected measured publication protocol")
    return exact


def main():
    sys.path.insert(0, str(TIMING.resolve()))
    import review

    original = review.PUBLICATION
    if review.protocol(original) != RESTORED:
        raise ValueError("changed protocol receipt")
    with tempfile.TemporaryDirectory() as folder:
        study = original._replace(directory=Path(folder))
        study.protocol.write_bytes(captured(original.protocol.read_bytes()))
        study.protocol.with_suffix(".sha256").write_text(f"{COLLECTED}  protocol.md\n")
        options = argparse.Namespace(
            directory=original.directory, raw=None, readme=True, create=False
        )
        review.archive(
            options,
            study,
            review.source,
            lambda data, versions: review.tables(
                review.restore(data, versions, study), study
            ),
        )


if __name__ == "__main__":
    main()
