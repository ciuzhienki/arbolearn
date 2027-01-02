"""Check the collection receipt after the fact and enforce complete time records."""

import hashlib
import json
import re

from catalog import DESIGNS, PACKET, RECORD
from geometry import SETTINGS, VARIANTS


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate receipt field")
    return dict(pairs)


def timing(paths, count):
    first = 0
    rows = []
    if len(paths) not in (1, 2, 4) or count % len(paths):
        raise ValueError("invalid worker layout")
    for path in paths:
        lines = [v.split("\t") for v in path.read_text().splitlines()]
        if not lines:
            raise ValueError("empty worker timing")
        label, start, n, wall = lines[0]
        if (
            label != "blocks"
            or int(start) != first
            or int(n) != count // len(paths)
            or int(n) < 1
            or int(wall) <= 0
        ):
            raise ValueError("wrong or missing shard")
        row = {"first": first, "count": int(n), "wall_ns": int(wall), "designs": {}}
        first += int(n)
        work = 0
        for design, fields in zip(DESIGNS, lines[1:], strict=True):
            tag, name, packets, generation, reduction = fields
            if (tag, name) != ("design", design) or int(packets) != len(SETTINGS) * int(
                n
            ):
                raise ValueError("wrong or missing timing row")
            if min(int(generation), int(reduction)) <= 0:
                raise ValueError("missing timing")
            row["designs"][name] = {
                "generation_ns": int(generation),
                "exposure_reduction_ns": int(reduction),
            }
            work += int(generation) + int(reduction)
        if work > int(wall):
            raise ValueError("design times exceed worker elapsed time")
        rows.append(row)
    if first != count:
        raise ValueError("incomplete timing coverage")
    return rows


def receipt(paths, n, elapsed, binary_sha, words, ticks_sha):
    clocks = timing(paths, n)
    if not re.fullmatch("[0-9a-f]{64}", binary_sha):
        raise ValueError("expected an external executable fingerprint")
    if type(elapsed) is not int or elapsed < max(row["wall_ns"] for row in clocks):
        raise ValueError("invalid collector clock")
    return {
        "threads": len(paths),
        "blocks": n,
        "wall_ns": elapsed,
        "executable_sha256": binary_sha,
        "words_sha256": digest(words),
        "ticks_sha256": ticks_sha,
        "time_sha256": {p.name: digest(p.read_bytes()) for p in paths},
        "timing": clocks,
    }


def verify(folder, n, words, binary_sha, receipt_sha):
    if len(words) != n * len(SETTINGS) * PACKET.size:
        raise ValueError("wrong word stream size")
    blob = (folder / "run.json").read_bytes()
    if digest(blob) != receipt_sha:
        raise ValueError("receipt checksum mismatch")
    doc = json.loads(blob, object_pairs_hook=_unique)
    if not isinstance(doc, dict):
        raise TypeError("expected a collection record")
    paths = sorted(folder.glob("*.time"))
    if set(folder.iterdir()) != {folder / "run.json", folder / "scores.bin", *paths}:
        raise ValueError("unexpected collection object")
    if [p.name for p in paths] != [f"{i:02d}.time" for i in range(len(paths))]:
        raise ValueError("invalid timing names")
    scores = folder / "scores.bin"
    expected = n * len(SETTINGS) * len(VARIANTS) * RECORD.size
    if scores.stat().st_size != expected:
        raise ValueError("wrong score stream size")
    data = scores.read_bytes()
    if len(data) != expected:
        raise ValueError("truncated stream")
    actual = receipt(paths, n, doc.get("wall_ns"), binary_sha, words, digest(data))
    if json.dumps(doc, sort_keys=True, allow_nan=False) != json.dumps(
        actual, sort_keys=True
    ):
        raise ValueError("collection record does not match observations")
    return data, actual
