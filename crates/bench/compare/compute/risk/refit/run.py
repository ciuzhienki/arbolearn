# usage: python3 -BS run.py --records DIR [--phase select|blind|repeat|review]
"""Collect or independently verify the refitting trial."""

import argparse
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "budget"))

from bridge import BLIND, ROOT, SELECT, digest
from evidence import COSTS, replay
from policies import HERE, bridge, require, settings, table, tune
from report import summarize


def verify(path):
    lines = (HERE / path).read_text().splitlines()
    if path == "source.sha256":
        inputs = "policies.py report.py run.py tests/test_refit.py protocol.md commitments.tsv"
        names = {(HERE / k).relative_to(ROOT).as_posix() for k in inputs.split()}
        require(names <= {r[66:] for r in lines}, "incomplete source inventory")
    else:
        require(
            len(lines) == 1 and lines[0][66:] == "selection.tsv",
            "missing selection lock",
        )
    for row in lines:
        checksum, name = row.split("  ")
        require(
            digest(ROOT / name if path == "source.sha256" else HERE / name) == checksum,
            f"changed {name}",
        )


def keys(path, panels):
    bridge.inventory()
    verify("source.sha256")
    previous = ". reuse minimum suffix commitment execution budget"
    old = {
        int(r.split()[1]) >> 18
        for name in previous.split()
        for r in (HERE.parent / name / "seeds.tsv").read_text().splitlines()
    }
    seals = dict(r.split() for r in (HERE / "commitments.tsv").read_text().splitlines())
    seeds = {}
    for raw in path.read_bytes().splitlines(keepends=True):
        k, s = raw.decode().split()
        require(
            k not in seeds and seals.get(k) == hashlib.sha256(raw).hexdigest(),
            "seed commitment",
        )
        v = int(s)
        require(0 <= v < 2**64 and v >> 18 not in old, "repeated seed")
        old.add(v >> 18)
        seeds[k] = v
    require(panels.keys() == seeds.keys(), "missing seed")
    return seeds


def archive(folder):
    names = sorted(
        f"{k}.{ext}" for k in SELECT | BLIND for ext in ("csv.xz", "time.tsv")
    )
    require(
        sorted(f.name for f in folder.iterdir()) == names, "missing or extra records"
    )
    return "".join(f"{digest(folder / name)}  {name}\n" for name in names)


def run(args, work):
    folder, phase = args.records, args.phase
    seeds = keys(args.seeds, SELECT if phase == "select" else SELECT | BLIND)
    if phase == "review":
        require(
            archive(folder) == (HERE / "records.sha256").read_text(), "changed records"
        )
    else:
        binary = bridge.build(work)
        if phase != "blind":
            bridge.collect(binary, folder, seeds, SELECT)
    data, charges, _ = replay(folder, work, seeds, SELECT)
    pick, scores = tune(data)
    if phase == "select":
        print(scores, end="")
        return
    verify("selection.sha256")
    require(scores == (HERE / "selection.tsv").read_text(), "selection lock")
    config = settings(pick)
    if phase != "review":
        bridge.collect(binary, folder, seeds, BLIND, config)
    blind, extra, _ = replay(folder, work, seeds, BLIND, config)
    out = summarize(blind, pick, work)
    out["costs.tsv"] = table([COSTS.split(), *charges, *extra])
    verify("source.sha256")
    if phase == "blind":
        out["records.sha256"] = archive(folder)
        args.export.mkdir(parents=True, exist_ok=True)
        for k, text in out.items():
            with (args.export / k).open("x") as f:
                f.write(text)
        return
    for k, text in out.items():
        expected = (HERE / k).read_text()
        if phase == "repeat" and k == "costs.tsv":

            def stable(s):
                return [
                    [
                        x
                        for k, x in zip(COSTS.split(), r.split("\t"), strict=True)
                        if not k.endswith("_ns")
                    ]
                    for r in s.splitlines()
                ]

            text, expected = map(stable, (text, expected))
        require(text == expected, f"changed {k}")
    print("Verified evidence, decisions, scores, and all paired contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--phase", default="review", choices=("select", "blind", "repeat", "review")
    )
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    require(
        bool(args.export) == (args.phase == "blind"),
        "export only for initial blind analysis",
    )
    with TemporaryDirectory() as tmp:
        run(args, Path(tmp))
