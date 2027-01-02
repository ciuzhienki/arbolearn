"""Fixed menus, balanced histories, and independent development choices."""

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRUST = HERE.parent / "trust"
sys.path.insert(1, str(TRUST))
import repeat
from reconstruct import FIXED, require
from trust.review import HORIZONS, row

POLICIES = (*FIXED, "evidence", "practice")
PRIMARY = ("target", "quarter", "evidence", "practice")
PILOT = (("develop", 8710000, 32), ("validate", 8720000, 96))


def panels(stage="all"):
    old = [*repeat.previous.panels(), *repeat.panels()]

    def verify(file):
        repeat.previous.verify(f"matched/{file}.sha256", HERE)

    verify("protocol")
    runs = list(PILOT)
    if stage != "develop":
        verify("development")
    if stage == "all":
        verify("selection")
        protocol = (HERE / "protocol.md").read_text()
        rows = (HERE / "seeds.tsv").read_text().splitlines()
        for expected, line in zip("ab", rows, strict=True):
            name, raw = line.split("\t")
            draw = bytes.fromhex(raw)
            digest = hashlib.sha256(draw).hexdigest()
            require(
                name == expected
                and len(draw) == 32
                and f"{name.upper()} uses `{digest}`" in protocol,
                "blind seed commitment",
            )
            runs.append((name, int.from_bytes(draw[:6], "big") * 65536, 384))
    for panel in runs:
        _, first, n = panel
        require(
            all(first + n <= s or s + k <= first for _, s, k in old),
            "overlap with prior histories",
        )
        old.append(panel)
    return runs[:1] if stage == "develop" else runs


def variants(split, h, choices, selected):
    if split == "develop":
        return [(name, k) for name in POLICIES for k in range(9)]
    names = POLICIES if split == "validate" else dict.fromkeys((*PRIMARY, selected[h]))
    return [(name, choices[h][name]) for name in names]


def select(totals):
    """Use integer totals. Dict order for a tie is the order of the fixed weights."""
    return {h: max(FIXED, key=totals[h].__getitem__) for h in HORIZONS}


def tune(totals):
    result = {}
    for h in HORIZONS:
        result[h] = {}
        for name in POLICIES:
            result[h][name] = min(
                range(9),
                key=lambda k, h=h, name=name: (-totals[h][name, k], k % 3, k // 3),
            )
    return result


def choices_table(choices):
    return row("horizon", *POLICIES) + "".join(
        row(h, *(choices[h][name] for name in POLICIES)) for h in HORIZONS
    )


def selected_table(selected):
    return row("horizon", "selected") + "".join(row(h, selected[h]) for h in HORIZONS)
