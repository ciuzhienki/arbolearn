"""Read and verify initial segments of the four selected fits."""

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
from accuracy import require
from panel import sha


def collect(root, out, programs, gpu):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from control_drift import snapshots

    out.mkdir()
    width = 2 if gpu else 1
    require(len(os.sched_getaffinity(0)) == width, "wrong affinity")
    os.environ.update(
        RAYON_NUM_THREADS=str(width), MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    if gpu:
        from graphics import device

        print(device())
    for name in ("10-04",) if gpu else ("01-04", "17-10", "02-04"):
        for arm in ("base", "wider"):
            program = programs / (("gpu-" if gpu else "") + arm)
            digest = sha(program)
            print(name, arm, digest, flush=True)
            if gpu:
                file = root / "graphics" / "b" / f"{name}-{arm}.json.gz"
                manifest = root / "graphics/b/design.json"
                saved = json.loads(manifest.read_text())["workers"][arm]
            else:
                file = root / "b" / f"{name}.json.gz"
                manifest = root / "b/inputs.json"
                saved = json.loads(manifest.read_text())["programs"][arm]
            require(saved == digest, "changed worker")
            with gzip.open(file, "rt") as f:
                original = json.load(f)
            if not gpu:
                original = original[arm + "-burn"]
            prior = original["header"]
            env = dict(os.environ)
            if gpu:
                env.update(CUBECL_ENVIRONMENT="q-control-" + digest[:16])
            header, result = snapshots(
                program, prior["problem"]["spec"], cuda=gpu, environment=env
            )
            require(result.path is not None, f"prefix mismatch {result.issue}")
            for field in ("weights", "problem", "build", "backend"):
                require(header[field] == prior[field], f"changed {field}")
            for key in ("online", "target", "losses"):
                data = original["fit" if key == "losses" else "model"][key]
                require(np.array_equal(getattr(result, key), data), f"changed {key}")
            np.savez_compressed(
                out / f"{name}-{arm}.npz", path=result.path, losses=result.losses
            )
            print("checked", result.path.shape, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--gpu", action="store_true")
    args = cli.parse_args()
    collect(args.archive, args.out, args.archive / "build", args.gpu)
