"""Run wide.py [--window] TEST_BIN NEW_DIR [12] for the wider outputs."""

import math
import sys

from interleaved import Study

WIDE = Study(
    panels={
        "odd": (17, 37, 129, (1, 16, 17, 18)),
        "wide": (64, 128, 1024, (1, 64, 65)),
        "board": (16, 192, 67, (1, 16, 17)),
    },
    arms=("dense", "write", "transaction"),
    order=("012", "210", "021", "102", "201", "120"),
    comparisons=(
        ("write", "dense"),
        ("transaction", "write"),
        ("transaction", "dense"),
    ),
    warm_ns=30_000_000,
    calls=203,
)


def check_layout(layout, outputs):
    pitch, align, grain = layout
    if (
        any(type(v) is not int or v <= 0 for v in layout)
        or pitch < 4 * outputs
        or pitch % 4
        or grain != align // math.gcd(pitch, align)
    ):
        raise ValueError("invalid pitch, alignment or drop grain")
    return pitch, align, grain


class Window(Study):
    def checked(self, rows, samples, shift):
        layouts = {}
        for row in super().checked(rows, samples, shift):
            value = check_layout(row["layout"], row["outputs"])
            if layouts.setdefault(row["model"], value) != value:
                raise ValueError("layout changed within a process")
            yield row


WINDOW = Window(
    WIDE.panels,
    ("full", "narrow", "aligned"),
    WIDE.order,
    (("narrow", "full"), ("aligned", "full"), ("aligned", "narrow")),
    WIDE.warm_ns,
    WIDE.calls,
)


def window_layouts(trials):
    result = {}
    for trial in trials:
        for row in trial:
            if result.setdefault(row["model"], row["layout"]) != row["layout"]:
                raise ValueError("layout changed across processes")
    return result


def window_requests(model, arm, layout, live):
    n, inputs, outputs, _ = WIDE.panels[model]
    pitch, alignment, grain = check_layout(layout, outputs)
    for up, _ in live:
        m = up // (inputs * 4)
        k = {"full": n, "narrow": m, "aligned": m + (n - m) % grain}[arm]
        if (n - k) * pitch % alignment:
            raise ValueError("unaligned slice needs separate kernel accounting")
        yield up, k * outputs * 4


if __name__ == "__main__":
    if sys.argv[1:2] == ["--window"]:
        del sys.argv[1]
        WINDOW.run()
    else:
        WIDE.run()
