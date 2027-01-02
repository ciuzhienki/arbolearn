"""Recheck T4 receipts, selected controls, full stored values, and loaded libraries."""
# usage: python3 -BS audit.py DIRECTORY [--aligned] [--published]

import argparse
import contextlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import geometric_mean

import ranks
from confirm_review import interval, read, require, review, verify_receipt

SOURCES = {
    "development": "dev2",
    "validation": "screen",
    "a": "confirm-a",
    "c": "recovery",
    "aligned": "aligned",
}


def training_calls(path, peer):
    """Recompute scalar medians from raw calls, independently of saved summaries."""
    return {
        name: sorted(t for block in path[name]["blocks_ns"] for t in block)
        for name in ("rust", peer)
    }


def check_values(case, peer):
    bad = total = 0
    for op in ("train", "infer"):
        data = case[op]
        a, b = data["rust"], data[peer]
        require(not data["policy_difference"]["states"], "changed action")
        for name in ("mean", "start"):
            require(a["quality"][name] == b["quality"][name], "return")
        expected = case["spec"]["steps"] if op == "train" else 0
        require(len(a["losses"]) == len(b["losses"]) == expected, "trace length")
        for x, y in zip(
            [*a["values"], a["losses"]], [*b["values"], b["losses"]], strict=True
        ):
            for u, v in zip(x, y, strict=True):
                require(math.isfinite(u) and math.isfinite(v), "nonfinite")
                total += 1
                bad += abs(u - v) > 5e-6 + 5e-5 * abs(v)
    return bad, total


def screen(out, phase):
    dev = phase == "development"
    failures, times, inputs = [], {}, {}
    programs = read(out / "programs.json")
    files = sorted(
        p
        for p in out.glob("*.json")
        if p.stem.startswith(
            ("d0-", "d1-", "d2-", "d3-", "d4-", "original-", "screen-")
        )
        or p.stem in ("irregular", "dqn")
    )
    for path in files:
        name = path.stem
        trial = read(path)
        peer = trial["peer"]
        arm = name.split("-")[1] if dev or name.startswith("original-stock") else "lt"
        require(programs[arm] == trial["program_sha256"], "program")
        ratios, timing = [], []
        bad = total = 0
        for case in trial["results"].values():
            spec = case["spec"]
            key = tuple(
                spec[k] for k in ("task", "method", "seed", "steps", "hidden", "batch")
            )
            digest = case["replay_sha256"], case["workload_sha256"]
            require(inputs.setdefault(key, digest) == digest, "input identity")
            defects, size = check_values(case, peer)
            bad += defects
            total += size
            calls = training_calls(case["train"], peer)
            scores = {}
            for side, array in calls.items():
                n = len(array)
                require(n in (90, 252) and min(array) > 0, "block counts")
                median = (array[n // 2 - 1] + array[n // 2]) / 2e3
                require(
                    math.isclose(
                        median, case["train"][side]["median_us"], abs_tol=0.001
                    ),
                    "pooled median",
                )
                scores[side] = median
            timing.append(scores[peer])
            ratios.append(scores["rust"] / scores[peer])
        if bad:
            failures.append(name)
        times[name] = geometric_mean(timing)
        print(
            name,
            len(ratios),
            "peer us",
            round(times[name], 3),
            "ratio",
            round(geometric_mean(ratios), 5),
            "range",
            round(min(ratios), 5),
            round(max(ratios), 5),
            "failed",
            bad,
            "/",
            total,
        )
    if dev:
        require(len(files) == len(failures) == 5, "development grid")
    else:
        require(
            len(files) == 11
            and sorted(failures) == ["original-lt-native", "original-stock-native"],
            "validation grid",
        )
        require(
            min((t, key) for key, t in times.items() if key.startswith("screen-"))[1]
            == "screen-unroll",
            "selection",
        )


def compare(out, archive, phase, *, published=False):
    """Verify stored worker status, per-seed intervals, cross-worker libraries and traces."""
    with (
        contextlib.nullcontext()
        if published
        else contextlib.redirect_stdout(io.StringIO())
    ):
        ratios = review(out, None, phase, archive=archive, published=published)
    independent = ranks.analyze(out)
    for key, peer in ranks.PEERS.items():
        for op, statistic in (("train", "median"), ("train_p95", "p95")):
            raw = independent["panels"][key][statistic]
            by_seed = ratios[peer, op]
            normal = interval([geometric_mean(row) for row in by_seed.values()])
            exact = tuple(float(raw[v]) for v in ("point", "lower", "upper"))
            require(
                all(
                    math.isclose(x, y, rel_tol=1e-14)
                    for x, y in zip(normal, exact, strict=True)
                ),
                "independent ranks",
            )
            print(phase, key, statistic, *[round(x, 7) for x in exact])
    libraries = Counter()
    drivers = set()
    identities = {}
    total = 0
    for file in sorted(out.glob("[01][0-9]-*.json")):
        trial = read(file)
        peer = trial["peer"]
        for name, case in trial["results"].items():
            failed, n = check_values(case, peer)
            require(not failed, f"trace {file.stem} {name}")
            total += n
            identities[file.stem, name] = (
                case["spec"],
                case["replay_sha256"],
                case["workload_sha256"],
            )
            for start in case["starts"]:
                for worker in ("rust", peer):
                    images = start["cuda_libs"][worker]
                    require(len(images["cuda"]) == 1, "CUDA driver")
                    drivers.add(images["cuda"][0])
                    if worker == "reference":
                        require(
                            "cublas" not in images and "cublasLt" not in images,
                            "stock images",
                        )
                        continue
                    version = "13.1.1.3" if phase == "c" and worker == "rust" else "12"
                    for lib in ("cublas", "cublasLt"):
                        files = images[lib]
                        require(
                            files == [f"lib{lib}.so.{version}"],
                            ("CUDA libraries", phase, worker, lib, files),
                        )
                    libraries[worker, version] += 1
    driver = "620.70.10" if phase == "a" else "580.178.04"
    require(drivers == {f"libcuda.so.{driver}"}, ("CUDA driver", phase, drivers))
    print(phase, "checked values", total, "library starts", dict(libraries))
    return identities


def library_sensitivity(directory):
    runs = [directory / SOURCES[k] / "results" for k in ("c", "aligned")]
    programs = [read(p / "programs.json") for p in runs]
    print(
        "same executable hashes",
        {k: programs[0][k] == programs[1][k] for k in programs[0]},
    )
    tallies = Counter()
    changes = Counter()
    worst = Counter()
    for file in sorted(runs[0].glob("[01][0-9]-*.json")):
        a, b = (read(p / file.name) for p in runs)
        for task in a["results"]:
            x, y = (r["results"][task] for r in (a, b))
            for side in ("rust", a["peer"]):
                for op in ("train", "infer"):
                    old, new = x[op][side], y[op][side]
                    for values in ("values", "losses"):
                        rows = (old[values], new[values])
                        if values == "losses":
                            rows = ([rows[0]], [rows[1]])
                        for before, after in zip(*rows, strict=True):
                            if values == "values":
                                require(
                                    before.index(max(before))
                                    == after.index(max(after)),
                                    "cross-session move",
                                )
                            for u, v in zip(before, after, strict=True):
                                tallies[side] += 1
                                changes[side] += float(u).hex() != float(v).hex()
                                worst[side] = max(worst[side], abs(u - v))
                    for metric in ("mean", "start"):
                        require(
                            old["quality"][metric] == new["quality"][metric],
                            "cross-session return",
                        )
    print("same-input diagnostics", dict(tallies), dict(changes), dict(worst))


def run(directory, aligned, *, published=False):
    if published:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from published import verify

        verify(directory, "training-turing")
        print("Public measurements only. Worker logs and total costs are excluded.")
    inputs = {}
    for phase, folder in SOURCES.items():
        if phase == "aligned" and not aligned:
            continue
        root = directory / folder
        out = root / "results"
        receipt = (
            None
            if published
            else root
            / ("receipts/records.tgz" if phase in ("c", "aligned") else "out.tgz")
        )
        if phase in ("development", "validation"):
            if not published:
                verify_receipt(out, receipt, phase)
            screen(out, phase)
        else:
            inputs[phase] = compare(out, receipt, phase, published=published)
        if published:
            continue
        steps = [json.loads(s) for s in (out / "steps.jsonl").read_text().splitlines()]
        require(all(step["exit"] == 0 for step in steps), "worker exit")
        print(phase, "seconds", round(sum(step["ns"] for step in steps) / 1e9, 3))
    if aligned:
        require(inputs["aligned"] == inputs["c"], "library diagnostic changed replays")
        print("all C assignments matched")
        library_sensitivity(directory)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--aligned", action="store_true")
    cli.add_argument(
        "--published", action="store_true", help="review the public measurement subset"
    )
    opts = cli.parse_args()
    run(opts.directory, opts.aligned, published=opts.published)
