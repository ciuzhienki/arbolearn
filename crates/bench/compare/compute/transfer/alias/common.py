"""Study identifiers, local seed commitments, and integrity checks."""

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRANSFER = HERE.parent
ROOT = HERE.parents[5]
sys.path.insert(1, str(TRANSFER))
import replay

Draw = replay.Draw
require = replay.require

EVIDENCE = ("structure", "separate", "pooled", "whole", "hits")
FRACTIONS = (0, 1, 2, 3, 4)
TUNING = ("local", "joint")
EARLY = (("develop", 25410000, 32), ("validate", 25420000, 128))
OLDER = ("", "trust", "matched", "layout", "initial", "drift", "continuation")
CASES = ("pair_reuse", "pair_move", "triple_reuse", "triple_move")
CONTRASTS = (
    ("fixed", "local"),
    ("joint", "structure"),
    ("joint", "target"),
    ("joint", "before"),
    ("joint", "pooled"),
    ("pooled", "separate"),
    ("pooled", "whole"),
    ("value", "joint"),
)
GRID = tuple(
    (evidence, update, fraction)
    for evidence in EVIDENCE
    for update in TUNING
    for fraction in FRACTIONS
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root, names):
    return "".join(f"{sha(root / name)}  {name}\n" for name in sorted(names))


def verify(manifest, root, expected=None):
    files = set()
    content = manifest.read_text(encoding="ascii")
    for line in content.splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        require(
            path.is_file()
            and not path.is_symlink()
            and root in path.resolve().parents
            and name not in files
            and sha(path) == digest,
            f"changed file {name}",
        )
        files.add(name)
    require(files and (expected is None or files == expected), "file inventory")
    return files


def sources():
    files = verify(HERE / "source.sha256", ROOT)
    required = {
        str((HERE / path).relative_to(ROOT))
        for path in (
            "common.py",
            "plans.py",
            "collect.py",
            "compare.py",
            "independent.py",
            "review.py",
            "test_alias.py",
            "fit.rs",
            "protocol.md",
        )
    }
    required.add(str((TRANSFER / "replay.py").relative_to(ROOT)))
    required.update(str((TRANSFER / d / "seeds.tsv").relative_to(ROOT)) for d in OLDER)
    require(required <= files and "src/lib.rs" in files, "source inventory")
    return {f for f in files if f.startswith("src/")}


def draws(path):
    for tag, line in zip("ab", path.read_text().splitlines(), strict=True):
        key, raw = line.split("\t")
        draw = bytes.fromhex(raw)
        require(tag == key and len(draw) == 32 and raw == draw.hex(), "panel draw")
        yield tag, draw


def panels(path):
    old = []
    for d in OLDER:
        width = 6 if d else 7
        for _, sample in draws(TRANSFER / d / "seeds.tsv"):
            start = int.from_bytes(sample[:width], "big") << (8 * (8 - width))
            old.append((start, start + (384 if d else 256)))
    runs = list(EARLY)
    protocol = (HERE / "protocol.md").read_text()
    for tag, sample in draws(path):
        digest = hashlib.sha256(sample).hexdigest()
        start = int.from_bytes(sample[:6], "big") * 65536
        require(f"{tag.upper()} uses `{digest}`" in protocol, "panel commitment")
        require(
            start >= 67108864
            and all(start + 384 <= s or stop <= start for s, stop in old),
            "overlapping panel",
        )
        old.append((start, start + 384))
        runs.append((tag, start, 384))
    return runs


def policies(chosen):
    """Return trial order, evidence, rule, and query fraction in quarters."""
    for name in EVIDENCE:
        yield "before" if name == "hits" else f"before_{name}", name, "before", 0
    if chosen is None:
        for name, mode, t in GRID:
            yield f"{name}_{mode}_{t}", name, mode, t
    else:
        yield "fixed", "hits", "joint", chosen["hits", "local"]
        yield "local", "hits", "local", chosen["hits", "local"]
        for name in EVIDENCE:
            label = "joint" if name == "hits" else name
            yield label, name, "joint", chosen[name, "joint"]
    for name in EVIDENCE:
        yield f"zero_{name}", name, "zero", 0
    yield "target", "", "target", 0
    yield "value", "hits", "value", 0
