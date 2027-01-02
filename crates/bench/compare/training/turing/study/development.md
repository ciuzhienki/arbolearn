# Identify the T4 training gap

The earlier T4 record used Double DQN with fixed replay, 64 steps, batch 64, hidden width 64, target period eight, two host threads, graph inference and graph training. Rust used the stock projections in `profile-graph,resident,cube-adam,cube-root,cube-loss`. The comparison against JAX included two warmups and 12 alternating blocks of 21 calls, on seed 41 for Lake, Cliff and Inventory. These are repeated calls on the same data.

Test the hypothesis that dense projections explain a substantial portion of the gap. The fixed development order is stock, linear, BLAS, Lt, stock. `panel.py` builds cumulative features under an unchanged release profile. Linear changes the Burn tape and bias/ReLU path. BLAS also replaces eligible products and reductions. Lt permits vendor epilogues **and** joint current and successor rows. Treat the last step as a bundle.

Use the median Rust warm fit time divided by the paired JAX median. Choose the lowest geometric mean across tasks for validation if the ratio is at least 20% smaller than the geometric mean of the two stock ratios, and the worker completes its comparisons. Require the same input identity, all legal scores and loss traces within the existing control tolerances, and report greedy disagreements. Any failure requires diagnosis before moving on. Measure prediction separately, retain warm p95, first use, device memory, startup, compilation, wall time and input fingerprints. Never pool timed calls as independent training runs.

One development pass, one correction after an identified problem, then freeze the candidates before using new seeds. Budget one T4 for up to 3,500 seconds per pass, and one device at a time per experiment. Reuse the locked dependencies and preserve the source inventory, compiler description, worker and device versions, timings, and logs outside Git. Development input inventory SHA-256 is `aafa8026a1fbcbfeb08fc5a62c0c8bc948db7ebe0cdf40f62b8c96739cbc6168`.

For a fresh development comparison on a host with CUDA, Rust 1.101.0, Python 3.13, JAX 0.12.2 with CUDA 12 and NumPy 2.5.5, set the CUDA library search path and use two new output directories.

```sh
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -B \
  crates/bench/compare/training/turing/panel.py "$out" "$target"
```

The first packaging attempt lacked seven declared examples for the validation crate. Cargo rejected the manifest before building or timing any worker. Add the declared targets without changing benchmark or library code. The new inventory, checked locally with locked Cargo resolution, is `f52e1122e3da28a62d4f4d650b0147262168aac0565d624913e3fff8b3ddda5a`.
