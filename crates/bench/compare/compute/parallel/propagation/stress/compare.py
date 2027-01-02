"""Geometry checks for the final schedule. The algorithm and timing code stay frozen."""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jobs
from collect import invoke
from compact.build_scalar import build, paired
from records import panel
from report import table

FIXTURE = """
                    "every" | "alternate" => {
                        let precise = fields[8] == "1";
                        let w = if precise { 128 } else { 64 };
                        let tile = j / w;
                        if j % w == 0 && (*signal == "every" || (tile + lane) % 2 == 0) {
                            let step = if precise { 64 } else { 16 };
                            let middle = steps / w / 2;
                            r[i] = 2_f64.powi(step * (tile as i32 - middle as i32));
                        }
                        false
                    }
                    "stagger" => {
                        if j == steps - 1 - 47 * lane {
                            r[i] = 1.;
                        }
                        false
                    }
"""


def specs():
    for i, signal in enumerate(("every", "alternate", "stagger")):
        for k, p in enumerate((2, 5)):
            for precise in (0, 1):
                name = f"s{i * 2 + k}-{signal}-{precise}"
                t = 4099 if i == 2 else 2048
                yield (
                    name,
                    123,
                    32,
                    t,
                    p,
                    signal,
                    "0.5",
                    "1",
                    precise,
                    (i + k + precise) % 2,
                )


def compile_worker(work, stage_only):
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        dest = Path(tmp) / "driver"
        shutil.copytree(HERE.parent / "driver", dest)
        path = dest / "experiment.rs"
        text = path.read_text()
        anchor = '                    "dense" => true,'
        jobs.require(text.count(anchor) == 1, "unexpected generator")
        path.write_text(text.replace(anchor, FIXTURE + anchor))
        paired.HERE = dest.parent
        build(work, stage_only, False)


def run(binary, records):
    stamp = jobs.digest(binary.read_bytes())
    records.mkdir(parents=True)
    with (records / "stress.tsv").open("xb") as out:
        invoke(binary, jobs.lines(specs()), jobs.ROUNDS, out)
    jobs.require(jobs.digest(binary.read_bytes()) == stamp, "worker changed")
    (records / "binary.sha256").write_text(f"{stamp}  propagation\n")


def report(records):
    stamp, name = (records / "binary.sha256").read_text().strip().split("  ")
    jobs.require(
        name == "propagation" and len(bytes.fromhex(stamp)) == 32, "invalid stamp"
    )
    cases = panel(records / "stress.tsv", list(specs()), jobs.ROUNDS)
    for c in cases:
        w, _, _, failed, d, m, low, replay, *_ = c.work
        n = c.steps // w
        b = c.lanes
        jobs.require(failed == b, "not all lanes failed")
        if c.signal == "every":
            jobs.require(
                d == m == b * (n - 2) and replay == b * (n - 1) * w,
                "wrong marker coverage",
            )
            jobs.require(low == d * c.precision, "missed hidden correction")
        elif c.signal == "alternate":
            jobs.require(2 * m == b * (n - 2), "unexpected alternating markers")
        else:
            jobs.require(m == b and d > 7 * b, "missing long correction chain")
    return table(
        "case planes width D M low_only old_rows replay_rows old_us local_us resident warm upload gap",
        (
            (
                c.name,
                c.planes,
                c.work[0],
                *c.work[4:7],
                c.lanes * c.steps,
                c.work[7],
                *(median(v[i] for v in c.pairs["resident"]) / 1000 for i in (1, 2)),
                *(c.ratio(m) for m in jobs.MODES),
                c.gap,
            )
            for c in cases
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--records", type=Path)
    args = parser.parse_args()
    if args.build:
        compile_worker(args.build.resolve(), args.stage_only)
    if args.run:
        run(args.run.resolve(), args.records)
    if args.records:
        print(report(args.records), end="")
