"""Alternate two warm processes without charging either for pipe traffic."""

import contextlib
import json
import subprocess

import numpy as np


@contextlib.contextmanager
def replay(runner, path):
    """Read a fresh accuracy report, then request timed native calls in blocks."""
    with subprocess.Popen(
        [runner.resolve(strict=True), "--resident-search", "--paired", path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:

        def read():
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("resident timing process closed its output")
            return json.loads(line)

        def request(count):
            print(count, file=proc.stdin, flush=True)
            return read()

        try:
            yield read(), request
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        if proc.returncode:
            raise RuntimeError(f"resident timing process exited with {proc.returncode}")


def validate(blocks, size):
    if blocks < 4 or blocks % 2 or not 1 <= size <= 10_000:
        raise ValueError(
            "use an even number of at least four pairs and 1 to 10000 calls per block"
        )


def alternate(queued, reference, blocks, size):
    """Balance order in neighboring pairs and keep all timed observations."""
    validate(blocks, size)
    samples = {"queued": [], "jax": []}
    for i in range(blocks):
        calls = [("queued", queued), ("jax", reference)]
        if i % 2:
            calls.reverse()
        for name, run in calls:
            times = run(size)
            if (
                len(times) != size
                or not np.isfinite(times).all()
                or not (np.asarray(times) > 0).all()
                or np.shape(times) != (size,)
            ):
                raise ValueError(f"invalid timing block from {name}")
            samples[name].append(times)
    rust, jax = (np.asarray(s) for s in samples.values())
    delta = np.median(rust, axis=1) - np.median(jax, axis=1)
    # Keep both orders together. This describes variation across adjacent
    # blocks in one run, conditional on this board panel and these weights.
    balanced = delta.reshape(-1, 2).mean(axis=1)
    rng = np.random.default_rng(7191)
    boot = rng.choice(balanced, size=(4096, len(balanced))).mean(axis=1)
    return {
        "samples_ms": samples,
        "pairs": blocks,
        "block_size": size,
        "faster_pairs": int((delta < 0).sum()),
        "mean_block_median_delta_ms": float(delta.mean()),
        "bootstrap_95_ms": np.quantile(boot, [0.025, 0.975]).tolist(),
    }
