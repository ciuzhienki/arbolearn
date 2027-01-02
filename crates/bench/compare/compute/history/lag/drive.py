# usage: python3 -BS drive.py BUILD --records DIR [--prepare DIR] [--workers N]
"""Build packets locally or repeat the entire gated experiment from seed openings."""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import design_lag as d
import recheck
from design_lag import HERE, require


def bundle(folder, worker, plan):
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copy2(worker, folder / "worker")
    shutil.copyfile(HERE / "dispatch.py", folder / "dispatch.py")
    (folder / "plan.json").write_text(d.jsonline(plan))


def launch(build, records, workers, prepare, retrained):
    source = recheck.check_sources()
    require(
        (build / "inputs.sha256").read_bytes() == (HERE / "rust.sha256").read_bytes(),
        "wrong worker inputs",
    )
    worker = build / "worker"
    binary = d.digest(worker)
    if not retrained:
        require(
            binary == (HERE / "worker.sha256").read_text().split()[0],
            "unregistered worker",
        )
    study = recheck.Review(records, source, retrained)
    pending = []
    for panel in d.PANELS:
        if panel == "a" and not study.opens:
            break
        stages = tuple(d.PANELS)[: tuple(d.PANELS).index(panel) + 1]
        bases = list(d.seedset(HERE, stages))[-1]
        plan = study.plan(panel, bases, binary)
        exists = (records / f"{panel}.json").is_file()
        if not exists:
            if prepare:
                folder = prepare / panel
                bundle(folder, worker, plan)
                print(panel, "packet", d.digest(folder / "plan.json"))
                if panel in ("development", "screen"):
                    return
                pending.append(panel)
                continue
            with tempfile.TemporaryDirectory(dir=build) as tmp:
                folder = Path(tmp) / panel
                bundle(folder, worker, plan)
                subprocess.run(
                    [
                        sys.executable,
                        "-BS",
                        folder / "dispatch.py",
                        folder,
                        records,
                        "--workers",
                        str(workers),
                    ],
                    check=True,
                )
        study.metadata(panel, bases)
        require(study.worker == binary, "different binary")
        if panel in ("a", "b"):
            pending.append(panel)
            continue
        print(panel, study.evaluate(panel, bases), "selection", study.selection())
        if panel == "screen":
            print(
                "admission",
                hashlib.sha256(study.output["admission.tsv"].encode()).hexdigest(),
                "open",
                study.opens,
            )
    if pending:
        print("Complete both independent panels before scoring")
    else:
        print("Stopped at the registered screen")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--prepare", type=Path, help="only make the next remote packet")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--retrained", action="store_true", help="allow a newly compiled worker"
    )
    args = parser.parse_args()
    launch(
        args.build.resolve(),
        args.records.resolve(),
        args.workers,
        args.prepare,
        args.retrained,
    )
