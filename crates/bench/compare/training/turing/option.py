"""Check the integrated feature against archived pre-integration CPU or CUDA runs."""

import argparse
import gzip
import json
import os
from pathlib import Path

from accuracy import SIZES, invoke, recorded, require
from graphics import ARMS, device, launch
from panel import sha

SENTINELS = ("01-04", "02-04", "17-10")


def cases(root, gpu):
    for phase in ("development", "b"):
        recorded(root / phase, phase)
    tags = [f"{SIZES['development']:02}-{i:02}" for i in range(12)] + list(SENTINELS)
    for i, tag in enumerate(tags):
        phase = "development" if i < 12 else "b"
        host = root / phase / f"{tag}.json.gz"
        with gzip.open(host, "rt") as f:
            baseline = json.load(f)
        spec = baseline["base-burn"]["header"]["problem"]["spec"]
        if i < 12:
            require(spec["seed"] == 41, "wrong development cases")
        if gpu:
            folder = root / "graphics/development"
            group = max(i - 11, 0)
            for arm in ARMS:
                path = folder / f"{group:02}-{tag[-2:]}-{arm}.json.gz"
                with gzip.open(path, "rt") as f:
                    reference = json.load(f)
                settings = spec | {"engine": "graph", "inference": "graph"}
                require(
                    reference["header"]["problem"]["spec"] == settings, "GPU inputs"
                )
                yield f"{phase}-{tag}-{arm}", arm, reference
        else:
            for engine in ("burn", "schedule"):
                for arm in ARMS:
                    key = f"{arm}-{engine}"
                    yield f"{phase}-{tag}-{key}", arm, baseline[key]


def stable(result):
    header = dict(result["header"])
    del header["setup_ns"]
    return {
        "header": header,
        "model": result["model"],
        "quality": result["quality"],
        **{
            phase: {k: result[phase][k] for k in ("losses", "values")}
            for phase in ("warmup", "fit")
        },
    }


def compare(reference, result, wider):
    expected = stable(reference)
    actual = stable(result)
    expected["header"]["build"] = expected["header"]["build"] | {"adam_bias_f64": wider}
    # Compare signed zeros as well. The workers serialize their floats as JSON.
    for key in expected:
        left, right = (
            json.dumps(r[key], sort_keys=True, allow_nan=False)
            for r in (expected, actual)
        )
        require(left == right, f"changed {key}")


def run(root, builds, out, gpu):
    count = 2 if gpu else 1
    require(len(os.sched_getaffinity(0)) == count, "set host affinity with taskset")
    os.environ.update(
        RAYON_NUM_THREADS=str(count), MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    out.mkdir()
    programs = {a: builds / (("gpu-" if gpu else "") + a) for a in ARMS}
    hashes = {a: sha(p) for a, p in programs.items()}
    require(len(set(hashes.values())) == 2, "identical programs")
    design = {
        "device": device() if gpu else "cpu",
        "affinity": sorted(os.sched_getaffinity(0)),
        "workers": hashes,
    }
    (out / "design.json").write_text(json.dumps(design, indent=2))
    checked = 0
    for tag, arm, reference in cases(root, gpu):
        print(tag, flush=True)
        settings = reference["header"]["problem"]["spec"]
        path = programs[arm].resolve()
        if gpu:
            result = launch(path, settings, hashes[arm], out / f"{tag}.err")
        else:
            result = invoke(path, settings)
        with gzip.open(out / f"{tag}.json.gz", "xt", compresslevel=2) as stream:
            json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        compare(reference, result, arm == "wider")
        checked += 1
    require(checked == (30 if gpu else 60), "missing cases")
    require(hashes == {a: sha(p) for a, p in programs.items()}, "changed worker")
    print(checked, "identical")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("builds", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--gpu", action="store_true")
    args = cli.parse_args()
    run(args.archive, args.builds, args.out, args.gpu)
