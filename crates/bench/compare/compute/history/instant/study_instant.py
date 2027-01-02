# usage: python3 -BS study_instant.py --records DIR [--build DIR] [--retrained]
"""Drive development and screening or reconstruct both from their registered records."""

import argparse
import gzip
import hashlib
import json
import statistics as st
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "lag"))
import build
import drive
import recheck
import signals
import targets as t
from targets import HERE, LAG, d, require


def manifest():
    files = {
        HERE / "protocol.md",
        HERE / "rust.sha256",
        HERE / "seeds.sha256",
        HERE / "worker.sha256",
        LAG / "dispatch.py",
        *HERE.glob("*.py"),
    }
    for mod in tuple(sys.modules.values()):
        filename = getattr(mod, "__file__", None)
        if filename and Path(filename).resolve().is_relative_to(HERE.parent):
            files.add(Path(filename).resolve())
    return build.manifest(files)


def source():
    build.verify()
    saved = (HERE / "rust.sha256").read_text()
    paths = [build.ROOT / line.split("  ", 1)[1] for line in saved.splitlines()]
    require(saved == build.manifest(paths), "Rust source mismatch")
    require(
        manifest() == (HERE / "source.sha256").read_text(), "analysis source mismatch"
    )
    return d.digest(HERE / "source.sha256")


def plan(panel, worker, version, roots, fixed, lock):
    return {
        "panel": panel,
        "source": version,
        "worker": worker,
        "dispatch": d.digest(LAG / "dispatch.py"),
        "selection": hashlib.sha256(lock.encode()).hexdigest() if lock else None,
        "jobs": [
            (task, i, request) for task, i, request, _ in t.jobs(panel, roots, fixed)
        ],
    }


def metadata(folder, packet):
    panel = packet["panel"]
    content, cost, info = recheck.files(panel)
    observed = json.loads((folder / info).read_text())
    for key, value in packet.items():
        if key != "jobs":
            require(observed[key] == value, "metadata mismatch")
    require(
        observed["plan"] == hashlib.sha256(d.jsonline(packet).encode()).hexdigest()
        and observed["n"] == len(packet["jobs"]),
        "packet mismatch",
    )
    require(
        observed["cost"] == d.digest(folder / cost)
        and observed["data"] == d.digest(folder / content),
        "archive digest",
    )
    require(
        all(
            type(observed[x]) is int and observed[x] > 0
            for x in ("workers", "children", "parent", "elapsed", "rss_kib")
        ),
        "measurement range",
    )


def records(folder, panel, roots, fixed, identity, costs):
    content, cost, _ = recheck.files(panel)
    with gzip.open(folder / content, "rt") as f, (folder / cost).open() as c:
        for (task, i, request, label), raw, timer in zip(
            t.jobs(panel, roots, fixed), f, c, strict=True
        ):
            _, sample = json.loads(raw)
            tick = json.loads(timer)[2]
            require(
                raw == d.jsonline([request, sample])
                and set(sample) == {"arms", "data"},
                "record order",
            )
            require(timer == d.jsonline([task, i, tick]), "timing order")
            tuple(t.timing.unpack(tick))
            identity.update(raw.encode())
            costs.append(tick)
            yield task, request, sample, label


class Evaluation:
    def __init__(self):
        self.fixed = {}
        self.costs = {}
        self.output = {}
        self.digest = []
        self.fits = [
            (
                "panel",
                "task",
                "updates",
                "model",
                "n",
                "huber",
                "last112",
                "last",
                "unsupported",
                "copies",
                "objective",
                "peak_norm",
                "clipped",
                "clipped_share",
                "fit_share",
            )
        ]
        self.policies = [
            (
                "task",
                "updates",
                "method",
                "n",
                "return",
                "stage_zero",
                "regret",
                "hit",
                "agreement",
                "gap_error",
                "unsupported",
                "se",
            )
        ]

    def analyze(self, folder, panel, roots, worker, version):
        start = perf_counter_ns()
        training = defaultdict(list)
        metrics = defaultdict(list)
        scores = defaultdict(list)
        self.costs[panel] = []
        planned = plan(
            panel, worker, version, roots, self.fixed, self.output.get("selected.tsv")
        )
        metadata(folder, planned)
        identity = hashlib.sha256()
        labels = scoring = 0
        for task, request, sample, label in records(
            folder, panel, roots, self.fixed, identity, self.costs[panel]
        ):
            table = None
            for n, xs, rows in signals.inspect(task, request, sample, training):
                if table is None:
                    stamp = perf_counter_ns()
                    table = (
                        list(d.balanced(task, xs, label))
                        if label
                        else d.exact_table(task, xs)
                    )
                    labels += perf_counter_ns() - stamp
                stamp = perf_counter_ns()
                if label:
                    values = tuple(d.estimate(table, (row[0] for row in rows)))
                else:
                    q = d.backward(table)[1]
                    results = [
                        d.metrics(table, q, a, p, sample["data"]["visible"])
                        for a, p in rows
                    ]
                    results.append(results[28 + self.fixed[task, n][1]])
                    for key, item in zip(t.NAMES, results, strict=True):
                        metrics[task, n, key].append(item)
                    values = tuple(r[0] for r in results)
                scores[task, n].append(values)
                scoring += perf_counter_ns() - stamp
        self.digest.append(f"{identity.hexdigest()}  {panel}.jsonl\n")
        self.fits.extend(
            (panel, *key, len(rows), *recheck.averages(rows))
            for key, rows in training.items()
        )
        for k, rows in metrics.items():
            self.policies.append(
                (
                    *k,
                    len(rows),
                    *recheck.averages(rows),
                    st.stdev(r[0] for r in rows) / len(rows) ** 0.5,
                )
            )
        stamp = perf_counter_ns()
        if panel == "development":
            self.fixed, self.output["development.tsv"], self.output["selected.tsv"] = (
                t.develop(scores)
            )
        else:
            (
                self.output["summary.tsv"],
                self.output["screen.tsv"],
                self.output["filters.tsv"],
            ) = t.screen(scores, self.fixed)
        print(
            panel,
            "labels_ns",
            labels,
            "scoring_ns",
            scoring,
            "analysis_ns",
            perf_counter_ns() - stamp,
            "review_ns",
            perf_counter_ns() - start,
            file=sys.stderr,
        )

    def finish(self, folder):
        expected = {x for stage in t.STAGES for x in recheck.files(stage)}
        require(
            {p.name for p in folder.iterdir()} == expected
            and tuple(self.costs) == t.STAGES,
            "incomplete archive",
        )
        self.output["records.sha256"] = "".join(
            f"{d.digest(folder / p)}  {p}\n" for p in sorted(expected)
        )
        self.output["observations.sha256"] = "".join(self.digest)
        self.output["fits.tsv"] = d.text(self.fits)
        self.output["policies.tsv"] = d.text(self.policies)
        self.output["costs.tsv"] = t.timing.summary(self.costs)
        return self.output


def execute(args):
    version = source()
    worker = (HERE / "worker.sha256").read_text().split()[0]
    if args.build:
        need = (HERE / "rust.sha256").read_bytes()
        require((args.build / "inputs.sha256").read_bytes() == need, "wrong build")
        actual = d.digest(args.build / "worker")
        require(worker == actual or args.retrained, "wrong worker")
        worker = actual
    elif args.retrained:
        worker = json.loads((args.records / "development.json").read_text())["worker"]
    study = Evaluation()
    for panel, roots in zip(t.STAGES, t.bases(t.STAGES), strict=True):
        if args.build and not (args.records / f"{panel}.json").is_file():
            packet = plan(
                panel,
                worker,
                version,
                roots,
                study.fixed,
                study.output.get("selected.tsv"),
            )
            if args.prepare:
                drive.bundle(args.prepare / panel, args.build / "worker", packet)
                return
            with tempfile.TemporaryDirectory(dir=args.build) as temp:
                folder = Path(temp) / panel
                drive.bundle(folder, args.build / "worker", packet)
                subprocess.run(
                    [
                        sys.executable,
                        "-BS",
                        folder / "dispatch.py",
                        folder,
                        args.records,
                        "--workers",
                        str(args.workers),
                    ],
                    check=True,
                )
        study.analyze(args.records, panel, roots, worker, version)
    tables = study.finish(args.records)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for file, contents in tables.items():
            (args.write / file).write_text(contents)
    else:
        recheck.compare(tables, HERE, args.retrained)
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--prepare", type=Path, help="only prepare the next packet")
    parser.add_argument("--workers", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", type=Path)
    group.add_argument("--retrained", action="store_true")
    execute(parser.parse_args())
