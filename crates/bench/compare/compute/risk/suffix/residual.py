# usage: python3 -BS residual.py --records DIR [--primitive]
"""Post hoc checks of severe cases and the primitive-only alternative."""

import argparse
import hashlib
import lzma
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from design import BANDS, BLIND, bounds, table, tail
from sample import ROOT, RUST


def describe(before, after, paths):
    """The first skill releases only at reset or goal, so later entries cannot run."""
    (a, x), (b, y) = before, after
    if x >= -200 and y >= -200:
        return None
    label = "removed" if y >= -200 else "introduced" if x >= -200 else "persisted"
    policy = b if label == "introduced" else a
    offset = policy.find("3")
    if len(policy) != 18 or not 0 <= offset <= 15 or policy[:offset] != "1" * offset:
        raise ValueError("cannot infer the first skill from a fast prefix")
    at = "0123456789abcdefgh"[offset]
    local = [route for route in paths if route.startswith(at)]
    clean = bool(local) and all(path[-1] == "0" for path in local)
    observed = any(at in path[4::4] and path[-1] == "1" for path in paths)
    return (label, offset), (1, clean, clean and len(local) == 3, observed, a == b)


def inspect(folder, stream=None):
    hashes = {
        name: sha
        for sha, name in (
            line.split() for line in (HERE / "records.sha256").read_text().splitlines()
        )
    }
    result = defaultdict(lambda: [0] * 5)
    cases_for_fit = []
    for panel in ("blind1", "blind2"):
        h = hashlib.sha256()
        counts = {2: 0, 3: 0}
        with lzma.open(folder / f"{panel}.csv.xz") as src:
            for raw in src:
                h.update(raw)
                if raw.startswith(b"case,"):
                    _, draw, field, *_ = raw.split(b",")
                    band = int(field)
                    paths = before = None
                if raw.startswith(b"policy,s75,"):
                    counts[band] += 1
                if stream is not None:
                    if raw.startswith((b"case,", b"setup,", b"evidence,75,")):
                        stream.write(raw)
                    if raw.startswith(b"policy,75,"):
                        direct = tuple(map(float, raw.split(b",")[3:]))
                    elif raw.startswith(b"policy,s75,"):
                        suffix = tuple(map(float, raw.split(b",")[3:]))
                        cases_for_fit.append((panel, band, int(draw), direct, suffix))
                    continue
                if band != 3:
                    continue
                if raw.startswith(b"evidence,75,"):
                    traces = raw.decode("ascii").strip().split(",")[-1]
                    paths = traces.removesuffix("/").split("/")
                    if not all(paths):
                        raise ValueError("empty skill path")
                elif raw.startswith(b"policy,75,"):
                    fields = raw.decode("ascii").split(",")
                    before = fields[2], float(fields[3])
                elif raw.startswith(b"policy,s75,"):
                    fields = raw.decode("ascii").split(",")
                    item = describe(before, (fields[2], float(fields[3])), paths)
                    if item is not None:
                        key, values = item
                        row = result[(panel, *key)]
                        for j, x in enumerate(values):
                            row[j] += x
        if counts != {2: 768, 3: 768} or h.hexdigest() != hashes[f"{panel}.csv"]:
            raise ValueError(f"incomplete or different {panel}")
    return result if stream is None else cases_for_fit


def assemble(work):
    (work / "modules.rs").write_text("pub mod evidence; pub mod score; pub mod task;\n")
    for name in ("task.rs", "evidence.rs", "score.rs"):
        shutil.copyfile(HERE.parent / name, work / name)
    shutil.copyfile(HERE / "primitive.rs", work / "primitive.rs")
    models = (HERE.parent / "reuse/replay.rs").read_text()
    flow = (HERE.parent / "forward.rs").read_text()
    (work / "models.rs").write_text(
        models[models.index("#[derive(") : models.index("fn audit(")]
    )
    (work / "flow.rs").write_text(
        flow[flow.index("#[derive(") : flow.index("fn verify(")]
    )
    return work / "primitive.rs"


def replan(folder, work):
    binary = work / "primitive"
    library = work / "libarbolearn.rlib"
    with (work / "inputs").open("w+b") as source:
        records = inspect(folder, source)
        source.seek(0)
        subprocess.run(
            [
                *RUST,
                "--crate-name=arbolearn",
                "--crate-type=lib",
                ROOT / "src/lib.rs",
                "-o",
                library,
            ],
            check=True,
        )
        subprocess.run(
            [*RUST, "--extern", f"arbolearn={library}", assemble(work), "-o", binary],
            check=True,
        )
        scores = subprocess.check_output([binary], stdin=source, text=True).splitlines()
    data = defaultdict(list)
    for (panel, band, draw, a, b), raw in zip(records, scores, strict=True):
        data[panel, band].append((draw, a, b, tuple(map(float, raw.split(",")))))
    attributes = [
        "return",
        "goal",
        "any",
        "repeat",
        "reset",
        "stay",
        "uniform_return",
        "uniform_goal",
        "uniform_any",
        "uniform_repeat",
        "uniform_reset",
    ]
    paired = [
        x + "_" + suffix for x in attributes[:3] for suffix in ("delta", "lo", "hi")
    ]
    rows = [
        [
            "panel",
            "band",
            "policy",
            "n",
            *attributes,
            "tail5",
            "severe",
            *paired,
            "new",
            "removed",
            "losses",
            "worst",
            "draw",
        ]
    ]
    for panels in (BLIND, BLIND[:1], BLIND[1:]):
        for band in (2, 3):
            group = [row for p in panels for row in data[p, band]]
            if len(group) != 768 * len(panels):
                raise ValueError("missing policies")
            for k, name in enumerate(("Direct", "Suffix", "Primitive"), 1):
                values = [r[k] for r in group]
                effects = [[r[k][j] - r[3][j] for r in group] for j in range(3)]
                dr = effects[0]
                worst = dr.index(min(dr))
                rows.append(
                    (
                        "both" if len(panels) == 2 else panels[0],
                        BANDS[band],
                        name,
                        len(group),
                        *(fmean(col) for col in zip(*values, strict=True)),
                        tail([x[0] for x in values]),
                        sum(x[0] < -200 for x in values),
                        *(v for change in effects for v in bounds(change, 0.05)),
                        sum(r[k][0] < -200 <= r[3][0] for r in group),
                        sum(r[3][0] < -200 <= r[k][0] for r in group),
                        sum(d < -1e-8 for d in dr),
                        dr[worst],
                        group[worst][0],
                    )
                )
    return table(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--primitive", action="store_true")
    args = parser.parse_args()
    try:
        if args.primitive:
            with TemporaryDirectory() as tmp:
                print(replan(args.records, Path(tmp)), end="")
            sys.exit(0)
        data = inspect(args.records)
    except (
        OSError,
        ValueError,
        lzma.LZMAError,
        subprocess.CalledProcessError,
    ) as error:
        sys.exit(f"residual check failed: {error}")
    print("panel\tchange\tposition\tn\tclean\tthree_clean\tshared_fall\tunchanged")
    for group, counts in sorted(data.items()):
        print(*group, *counts, sep="\t")
