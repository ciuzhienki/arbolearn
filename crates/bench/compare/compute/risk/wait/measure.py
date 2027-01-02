"""Run the staged study or verify its complete archive without collecting new observations."""

import argparse
import lzma
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import BILL, decode
from prepare import BLIND, HERE, SELECT, build, inventory, prior, require, seeds
from report import summarize, table, tune


def trial(opts, temp):
    source = (HERE / "source.sha256").read_text()
    require(source == inventory(), "changed sources")
    phase = opts.phase
    root = opts.records
    keys = seeds(opts.seeds, SELECT if phase == "select" else SELECT | BLIND)
    if phase == "review":
        require(
            prior.archive(root) == (HERE / "records.sha256").read_text(),
            "changed records",
        )
    else:
        root.mkdir(parents=True, exist_ok=True)
    program = build(temp)
    bills = [BILL]
    clocks = [["phase", "tasks", "physical", "nanoseconds"]]

    def panel(name, count, config):
        cmd = [program, str(keys[name]), str(count), config]
        file = root / f"{name}.txt.xz"
        log = root / f"{name}.ns"
        if phase == "review" or (phase == "blind" and name in SELECT):
            text = lzma.decompress(file.read_bytes())
        else:
            start = perf_counter_ns()
            text = subprocess.check_output([*cmd, "generate"])
            elapsed = perf_counter_ns() - start
            with file.open("xb") as f:
                f.write(lzma.compress(text, preset=1))
            with log.open("x") as f:
                f.write(f"{elapsed}\n")
        data, raw, rows = decode(text, name, count)
        require(
            subprocess.check_output([*cmd, "replay"], input=raw) == text,
            "policy replay disagreement",
        )
        bills.extend(rows)
        width = 5 if name in SELECT else 6
        clocks.append(
            (
                name,
                width * count,
                (296 + 54 * (width - 2)) * count * 8,
                int(log.read_text()),
            )
        )
        return data

    config, selected = tune(*(panel(s, n, "select") for s, n in SELECT.items()))
    if phase == "select":
        print(selected, end="")
        return
    require(
        selected == (HERE / "selection.tsv").read_text()
        and (HERE / "selection.sha256").read_text()
        == f"{prior.digest(selected.encode())}  selection.tsv\n",
        "changed selection",
    )
    out = summarize(*(panel(s, n, config) for s, n in BLIND.items()))
    out["charges.tsv"] = table(bills)
    out["clocks.tsv"] = table(clocks)
    require(source == inventory(), "changed sources")
    if phase == "blind":
        out["records.sha256"] = prior.archive(root)
        opts.export.mkdir(parents=True, exist_ok=True)
        for name, text in out.items():
            with (opts.export / name).open("x") as f:
                f.write(text)
    else:
        for name, text in out.items():
            expected = (HERE / name).read_text()
            if phase == "repeat" and name == "clocks.tsv":

                def counts(s):
                    return [line.rsplit("\t", 1)[0] for line in s.splitlines()]

                expected, text = map(counts, (expected, text))
            require(text == expected, f"changed {name}")
        print("Verified the banks, schedules, scores, and complete comparison tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument(
        "--phase", choices=("review", "select", "blind", "repeat"), default="review"
    )
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    require(
        bool(args.export) == (args.phase == "blind"),
        "export only during first blind analysis",
    )
    with TemporaryDirectory() as tmp:
        trial(args, Path(tmp))
