"""Build a Rust host offline and run its recurrent evaluator on one temporary CPU or L4."""

from pathlib import Path

import modal

app = modal.App("arbolearn-host-benchmark")
image = modal.Image.from_registry(
    "rust:slim-bookworm", add_python="3.12"
).uv_pip_install("jax[cuda12]==0.12.1", "mctx==0.0.71", "pgx==2.6.0")
WORK = "/root/benchmark"
if modal.is_local():
    here = Path(__file__).resolve().parent
    repo = here.parents[3]
    for path in (
        repo / "Cargo.toml",
        repo / "Cargo.lock",
        *(
            source
            for name in ("mdp", "numerics", "sampling")
            for crate_dir in [repo / "crates" / name]
            for source in (
                crate_dir / "Cargo.toml",
                *sorted((crate_dir / "src").rglob("*.rs")),
            )
        ),
        repo / "crates/bench/runner/Cargo.toml",
        repo / "crates/envs/Cargo.toml",
        repo / "crates/validation/Cargo.toml",
        *sorted((repo / "crates/validation/src").rglob("*.rs")),
        *sorted((repo / "crates/envs/src").rglob("*.rs")),
        *sorted((repo / "src").rglob("*.rs")),
        *sorted((repo / "crates/bench/runner/src").rglob("*.rs")),
        *sorted((repo / "research/jax/arbolearn_jax").glob("*.py")),
        *(
            here / f"{module}.py"
            for module in (
                "common",
                "othello_net",
                "neural_bench",
                "host_model",
                "host_bench",
                "test_host_bench",
                "test_neural_bench",
            )
        ),
        here / "othello_fit/__init__.py",
        repo / "archives/lab/othello/positions/endgames-14.json",
    ):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"unexpected link in benchmark sources: {path}")
        image = image.add_local_file(
            path, f"{WORK}/{path.relative_to(repo).as_posix()}"
        )


@app.function(image=image, cpu=4, memory=8192, timeout=540, max_containers=1, retries=0)
def benchmark(device: str, options: list[str]):
    import os
    import subprocess
    import sys

    os.environ["JAX_PLATFORMS"] = "cuda" if device == "gpu" else "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["PYTHONPATH"] = f"{WORK}/research/jax"

    def run(*args):
        subprocess.run(args, cwd=WORK, check=True)

    rust = ["--offline", "-p", "arbolearn-bench", "--bin", "recurrent"]
    run("rustc", "--version")
    run("cargo", "test", "--release", *rust)
    run("cargo", "build", "--release", *rust)
    run(
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "crates/bench/compare/python",
        "-p",
        "test_*bench.py",
        "-v",
    )
    run(
        sys.executable,
        "-u",
        "crates/bench/compare/python/host_bench.py",
        device,
        "archives/lab/othello/positions",
        *options,
    )


@app.local_entrypoint()
def main(
    gpu: bool = False,
    batch: int = 32,
    budget: int = 128,
    packets: str = "1",
    rows: int = 0,
    repeat: int = 3,
    compare: bool = False,
    smoke: bool = False,
):
    holdout = 32 if smoke else 256
    sizes = [int(n) for n in packets.split(",")]
    if min(batch, budget, repeat, *sizes) < 1 or rows < 0 or holdout % batch:
        raise ValueError("use positive sizes and a batch size dividing the holdout")
    options = [
        "--batches",
        str(batch),
        "--budget",
        str(budget),
        "--packets",
        *map(str, sizes),
        "--repeat",
        str(repeat),
        *(["--rows", str(rows)] if rows else []),
        *(["--compare"] if compare else []),
        *(
            [
                "--holdout",
                str(holdout),
                "--epochs",
                "1",
                "--blocks",
                "1",
                "--width",
                "8",
            ]
            if smoke
            else []
        ),
    ]
    runner = benchmark.with_options(gpu="L4") if gpu else benchmark
    runner.remote("gpu" if gpu else "cpu", options)
