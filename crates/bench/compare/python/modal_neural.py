"""Fit and compare both search implementations on a single ephemeral Modal L4."""

from pathlib import Path

import modal

app = modal.App("arbolearn-neural-benchmark")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "jax[cuda12]==0.12.1", "mctx==0.0.71", "pgx==2.6.0"
)
if modal.is_local():
    here = Path(__file__).resolve().parent
    package = here.parents[3] / "research/jax/arbolearn_jax"
    for name in (
        "__init__.py",
        "_types.py",
        "_inputs.py",
        "_policy.py",
        "_backup.py",
        "_bandit.py",
        "_tree.py",
        "_search.py",
    ):
        image = image.add_local_file(
            package / name, f"/root/benchmark/arbolearn_jax/{name}"
        )
    image = image.add_local_file(
        here / "othello_fit/__init__.py", "/root/benchmark/othello_fit/__init__.py"
    )
    for path in (
        here / "common.py",
        here / "othello_net.py",
        here / "neural_bench.py",
        here / "test_neural_bench.py",
        here.parents[3] / "archives/lab/othello/positions/endgames-14.json",
    ):
        image = image.add_local_file(path, f"/root/benchmark/{path.name}")


@app.function(image=image, gpu="L4", timeout=330, max_containers=1, retries=0)
def benchmark(
    budget: int = 128,
    repeat: int = 5,
    width: int = 64,
    blocks: int = 2,
    value_source: str = "children",
    deep_budget: int = 0,
    batch: int = 0,
    max_depth: int = 0,
    distill: bool = False,
):
    import os
    import subprocess
    import sys

    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if distill:
        subprocess.run(
            [sys.executable, "-m", "unittest", "-v", "test_neural_bench"],
            cwd="/root/benchmark",
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "-u",
            "neural_bench.py",
            "gpu",
            ".",
            "--budget",
            str(budget),
            "--deep-budget",
            str(deep_budget),
            "--max-depth",
            str(max_depth),
            *(["--batches", str(batch)] if batch else []),
            "--repeat",
            str(repeat),
            "--width",
            str(width),
            "--blocks",
            str(blocks),
            "--value-source",
            value_source,
            *(["--distill"] if distill else []),
        ],
        cwd="/root/benchmark",
        check=True,
    )
