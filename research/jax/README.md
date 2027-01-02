# JAX Search Reference

Use [Rust](../../README.md#cpu-gpu-and-jax) for ordinary search and learning. This optional package implements batched tree search independently in JAX. It lets you compare decisions and timings or run experiments with a compiled transition function, nested state, and chance afterstates. The Rust libraries and the [native Python extension](../../crates/device/python/pyproject.toml) run without this package.

## Run the Reference

Use Python 3.12 or later with [JAX for your device](https://docs.jax.dev/en/latest/installation.html). Run these commands from the repository root to install the package and search a batch of take-away positions on a CPU.

```sh
python -m pip install ./research/jax
python examples/accelerator/take_away.py --backend jax --device cpu
```

The package name is still `arbolearn-jax`. Import [`arbolearn_jax`](arbolearn_jax/__init__.py) as before. To run directly from this checkout in an environment with JAX installed, set `PYTHONPATH=research/jax`. The [example](../../examples/accelerator/take_away.py) defaults to the Rust extension. Only `--backend auto` allows it to fall back to JAX.

## Check the Mathematics

From the root, run `scripts/check/learning jax` with the Python environment active and the [comparison crate](../../crates/bench/compare/Cargo.toml) dependencies already cached. The script tests CPU search with double precision disabled and enabled. It then compares the [JAX implementation](arbolearn_jax/_search.py) with a [Rust oracle](../../crates/bench/compare/examples/device_oracle.rs) on the same transition tables. The [reader](../../crates/bench/compare/python/device_oracle.py) checks actions, visit counts, values, and policies. The regular Rust checks run separately with `scripts/check/learning`.

## Compare Performance

The [execution report](../../docs/performance/rust-jax.md) separates first calls, warm timings, memory, and numerical errors. The [planner benchmark](../../crates/device/bench/planners.py) compares independent trees. The [control learner](../../crates/bench/compare/training/control_jax.py) and [supervised learner](../../crates/bench/compare/training/supervised/jax_peer.py) run their own JAX calculations independently of this search package.

Use the [measurement tools](../../crates/bench/measurements/README.md) for earlier studies. Follow the recorded paths and versions when using a restored historical checkout.
