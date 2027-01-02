"""Run the paired Othello benchmark on one ephemeral Modal GPU."""

from pathlib import Path

import modal

app = modal.App("arbolearn-device-benchmark")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "jax[cuda12]==0.12.1", "mctx==0.0.71", "pgx==2.6.0"
)
if modal.is_local():
    here = Path(__file__).resolve().parent
    repo = here.parents[3]
    for source in (
        here / "common.py",
        here / "mctx_bench.py",
        here / "device_bench.py",
        here / "device_oracle.py",
        here / "oracle_data.py",
        repo / "examples/accelerator/take_away.py",
        *sorted((repo / "examples/accelerator").glob("test_*.py")),
    ):
        image = image.add_local_file(source, f"/root/benchmark/{source.name}")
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
            repo / "research/jax/arbolearn_jax" / name,
            f"/root/benchmark/arbolearn_jax/{name}",
        )


@app.function(image=image, gpu="L4", timeout=480, max_containers=1, retries=0)
def benchmark(
    batch: int,
    budget: int,
    repeat: int,
    evaluator: str,
    reference: str,
    positions: bytes,
):
    import os
    import subprocess
    import sys

    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-v"],
        cwd="/root/benchmark",
        check=True,
    )
    if reference:
        path = Path("/root/benchmark/reference.jsonl")
        path.write_text(reference)
        subprocess.run(
            [
                sys.executable,
                "-u",
                "device_oracle.py",
                "--backend",
                "jax",
                "--reference",
                str(path),
            ],
            cwd="/root/benchmark",
            check=True,
        )
    if positions:
        Path("/root/benchmark/midgames-40.json").write_bytes(positions)
    for mode in ("constant", "rollout"):
        if evaluator not in (mode, "both"):
            continue
        subprocess.run(
            [
                sys.executable,
                "-u",
                "device_bench.py",
                "timing",
                "gpu",
                ".",
                "--batch",
                str(batch),
                "--budget",
                str(budget),
                "--repeat",
                str(repeat),
                "--memory",
                *(["--rollout"] if mode == "rollout" else []),
            ],
            cwd="/root/benchmark",
            check=True,
        )


@app.local_entrypoint()
def main(
    batch: int = 128,
    budget: int = 128,
    repeat: int = 3,
    evaluator: str = "both",
    reference: str = "",
):
    if evaluator not in ("constant", "rollout", "both", "oracle"):
        raise ValueError("expected constant, rollout, both or oracle")
    if evaluator == "oracle" and not reference:
        raise ValueError("oracle mode needs --reference exported by Rust")
    if min(batch, budget, repeat) < 1:
        raise ValueError("batch, budget and repeat must be positive")
    source = Path(reference).read_text() if reference else ""
    if reference:
        from oracle_data import parse_reference

        parse_reference(source)
    positions = b""
    if evaluator != "oracle":
        path = repo / "target/device-positions/midgames-40.json"
        positions = path.read_bytes()
        if not positions:
            raise ValueError(f"empty midgames file at {path}")
    benchmark.remote(batch, budget, repeat, evaluator, source, positions)
