"""Check every recorded stage and recompute selection, costs, and stopping rules offline."""

import argparse
import sys
from fractions import Fraction
from pathlib import Path

import capture
import plan
import results
import run
import shapes
import telemetry
from training import forward, panels, source

HERE = Path(__file__).resolve().parent
require = source.require


def render(value):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, Fraction)):
        return f"{float(value):.9f}"
    return str(value)


def table(rows):
    header = list(rows[0])
    lines = ["\t".join(header)]
    for row in rows:
        require(list(row) == header, "changed columns")
        lines.append("\t".join(map(render, row.values())))
    return ("\n".join(lines) + "\n").encode("ascii")


def hashes(out):
    files = sorted(out.rglob("*"))
    require(not any(p.is_symlink() for p in files), "unexpected link in records")
    return "".join(
        f"{capture.sha(p)}  {p.relative_to(out).as_posix()}\n"
        for p in files
        if p.is_file()
    ).encode("ascii")


def decoded(folder, expected):
    raw = (folder / "transcript.tsv").read_bytes()
    rows = [line for line in raw.splitlines(keepends=True) if line.startswith(b"X\t")]
    return forward.errors(expected, forward.decode(b"".join(rows)))


def calibration(out, seed, check):
    inputs = out / "input"
    for name, sha in source.FILES.items():
        require(capture.sha(inputs / name) == sha, "unrecognized checkpoint inputs")
    panels.verify(inputs, out / "shape/panels")
    info = capture.read_json(out / "forward/forward.json")
    backend = info["backend"]
    require(backend in ("cuda", "winograd"), "unknown service")
    reference = forward.reference(inputs)
    comparisons = []
    requests = plan.shapes(seed)
    for model in ("cpu", backend):
        folder = f"forward/{model}"
        check(folder, inputs / "development.txt", model, plan.forward())
        observed = decoded(out / folder, reference)
        expected = info["errors"][model]
        require(
            max(observed) < forward.LIMIT
            and all(
                abs(x - y) < 1e-12 for x, y in zip(observed, expected, strict=True)
            ),
            "numerical check failed",
        )
        comparisons.append(
            check(f"shape/{model}", out / "shape/panels/dev-a.txt", model, requests)
        )
    if backend == "cuda":
        prior = info["errors"]["winograd"]
        require((out / "forward/winograd").is_dir(), "lost failed attempt")
        if prior != "unavailable":
            err = decoded(out / "forward/winograd", reference)
            require(max(err) >= forward.LIMIT, "unnecessary fallback")
    return backend, shapes.report(requests, *comparisons).encode("ascii")


def verify(out, fresh=False):
    inventory = hashes(out)
    if not fresh:
        require(
            inventory == (HERE / "records.sha256").read_bytes(),
            "archive paths or hashes differ",
        )
    frozen = capture.read_json(out / "freeze.json")
    require(
        frozen["collector"] == run.bind() and frozen["library"] == run.library(),
        "wrong source snapshot",
    )
    require(frozen["conditions"] == plan.SIZE, "changed panel sizes")
    complete = capture.read_json(out / "complete.json")
    require(
        complete["limit"] == frozen["limit"] and (fresh or complete["limit"] is None),
        "truncated collection",
    )
    summaries = {
        "runs": [],
        "decisions": [],
        "contrasts": [],
        "screen": [],
        "frontier": [],
    }

    def check(*args):
        row, replies = telemetry.summary(out, frozen, *args)
        summaries["runs"].append(row)
        return replies

    work = out / "shape/panels"
    opened = {}
    keys = {}
    selected = choice = backend = None
    done = False
    for stage, count in plan.SIZE.items():
        directory = out / stage
        if done:
            require(
                not directory.exists() and not (out / f"{stage}.json").exists(),
                "post-stop records",
            )
            if stage in panels.STAGES:
                require(not any(work.glob(f"{stage}.*")), "panel opened after stop")
            continue
        require(
            capture.read_json(out / f"{stage}.json") == run.receipt(out, stage),
            "stage digest",
        )
        raw = (directory / "opened.seed").read_text().strip()
        board_seed, seed = plan.seeds(stage, raw)
        require(raw not in keys.values(), "reused secret")
        keys[stage] = raw
        if stage == "dev-a":
            backend, shape_report = calibration(out, seed, check)
        if stage in panels.STAGES:
            require(choice, "missing admission to independent stage")
            opened[stage] = (count, board_seed)
            panels.verify(out / "input", work, **opened)
            meta = capture.read_json(directory / "generate.json")
            require(
                meta["binary"] == frozen["generator"] and meta["elapsed_ns"] > 0,
                "generator",
            )
        path = work / f"{stage}.txt"
        truth = plan.legal_labels(count)
        answers = check(f"{stage}/labels", path, "fixture", truth)
        labels = answers[truth[0].key]["labels"]
        if stage in opened:
            require(
                (work / f"{stage}.tsv").read_bytes() == run.table_labels(labels),
                "wrong labels",
            )
        requests = plan.schedule(stage, seed, selected)
        replies = check(f"{stage}/study", path, backend, requests, labels)
        samples = results.group(stage, selected, labels, requests, replies)
        for sample in samples.values():
            changes = (
                None if stage == "dev-a" else results.discrepancy(samples, sample.cell)
            )
            summaries["decisions"].append(sample.row(stage, changes))
        if stage == "dev-a":
            selected = results.tune(samples)
            verdict = selected
        else:
            choice, contrasts, screen = results.assess(
                stage, seed, samples, selected, choice
            )
            require(
                capture.read_json(directory / "gates.json")
                == run.gates(contrasts, screen),
                "selection criteria changed",
            )
            verdict = choice
            for row in contrasts:
                cell = row["method"], row["budget"]
                summaries["contrasts"].append(
                    {
                        **row,
                        "quality_roots": len(samples[*cell, 32].actions),
                        "timed_roots": len(samples[*cell, row["batch"]].actions),
                    }
                )
            summaries["screen"].extend(screen)
            summaries["frontier"].extend(telemetry.frontier(stage, samples))
        require(
            capture.read_json(directory / "verdict.json") == {"result": verdict},
            "changed winner",
        )
        if verdict is None or stage in (frozen["limit"], "blind"):
            require(complete["last"] == stage, "incorrect stopping point")
            done = True
    require(done, "no stopping point")
    return {
        "records.sha256": inventory,
        "reveals.json": source.compact(keys) + b"\n",
        "selected.json": source.compact(selected) + b"\n",
        "shapes.tsv": shape_report,
        **{name + ".tsv": table(rows) for name, rows in summaries.items() if rows},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument(
        "--fresh",
        action="store_true",
        help="audit a new capture and write its tables separately",
    )
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.fresh and (not args.out or args.out.resolve() == HERE):
        cli.error("use a separate --out for a new capture")
    outputs = verify(args.records, args.fresh)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, data in outputs.items():
        if args.out:
            capture.write(args.out / name, data)
        else:
            require((HERE / name).read_bytes() == data, f"changed summary: {name}")
    print(f"Verified {len(outputs)} endgame outputs including every opened stage.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError) as exc:
        sys.exit(f"Endgame review failed: {exc}")
