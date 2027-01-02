"""Run four.py TEST_BIN NEW_DIR [12] for the narrow outputs."""

from interleaved import Study
from measure import PANELS

FOUR = Study(
    panels={m: (n, i, o, (1, n // 2, n, n + 1)) for m, (n, i, o) in PANELS.items()},
    arms=("dense", "write", "prefix", "transaction"),
    order=("0132", "1203", "2310", "3021"),
    comparisons=(
        ("transaction", "write"),
        ("transaction", "dense"),
        ("prefix", "transaction"),
    ),
    warm_ns=75_000_000,
    calls=301,
)

if __name__ == "__main__":
    FOUR.run()
