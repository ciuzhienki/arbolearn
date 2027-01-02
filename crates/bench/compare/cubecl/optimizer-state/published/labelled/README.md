# Resuming Adam for Labelled CUDA Groups

The [protocol](protocol.md) checks whether an ordinary learner can enter a CUDA graph, train in groups, and return to ordinary updates with its Adam history intact. The [session](resume.rs) lives only in a temporary test build. The [Rust library](../../../../../../../docs/design/learning.md#continue-training-on-resident-groups) now offers a narrower interface with one publication per call. The steps below reconstruct the experimental variants for comparison.

## Reproduce

Start at the repository root with Python 3.11 or later, GNU patch, and the project Rust toolchain. [Preparation](prepare.py) uses the [published Burn adapter](../README.md) with the locked `burn-optim` 0.22.1 and the separate projection layout.

```sh
study=crates/bench/compare/cubecl/optimizer-state/published/labelled
(cd "$study" && sha256sum -c protocol.sha256)
base=$(mktemp -d)
python3 -BS "$study/prepare.py" "$base/gpu"
cd "$base/gpu"
```

For remote execution, copy the generated `gpu` directory and run the following commands inside it. The [A16 setup](../../../workspace/README.md) uses CUDA 13 on Linux. Populate the Cargo cache before the offline test.

```sh
export CUDARC_CUDA_VERSION=13000 CARGO_INCREMENTAL=0
cargo fetch --locked --manifest-path crates/burn/Cargo.toml --target x86_64-unknown-linux-gnu
MCTS_TEST_CUDA=1 cargo test --locked --offline --release \
    --manifest-path crates/burn/Cargo.toml --no-default-features \
    --features profile-rolling,cube-blas --lib -- labelled:: --test-threads=1
```

## What the Tests Check

All three tests passed twice on the A16. The original two regression groups repeated the same rows. The second run checked different features and labels, with an assertion against a repeated group. It also covered one transaction over two groups, in reverse order. A bad index or an infinite loss in the second group left the entire transaction unpublished.

| Test | Evidence |
| --- | --- |
| [Supervised training](supervised.rs) | After three ordinary steps, replay a fixed pair of categorical batches or groups of three regression batches. Check each loss, the model, the clock, and eight moment tensors against ordinary updates. A frozen predictor must retain its original outputs. |
| [Rollback](supervised.rs) | Reject an invalid group index, a short schedule, a `NaN` learning rate, and an overflowing second loss. Compare the committed state and retry a valid group on the same graph. |
| [Policy and value](policy.rs) | Visit groups in reverse order with changing legal masks and two player values. Use groups of two for shared inputs and three for mixed root and auxiliary targets. Check each loss, the clock, and the weights. |

Both training tests vary the learning rates and compare one subsequent ordinary step on the live learner and a copy restored from checkpoint bytes. Numerical comparisons allow an absolute difference of `5e-5 * (1 + abs(reference))`. Only the supervised checks compare the moment tensors directly.

## Scope and Cost

The [bridge](../../../../../../burn/src/_adam/bridge.rs) requires a fully trainable local f32 model without gradient clipping, two Adam moments per parameter, and one positive clock shared by every parameter. A session borrows the learner exclusively and selects among preloaded groups of equal length. The graph reads a new schedule even for a single group with fixed inputs.

Adoption reads optimizer history to the host once. Each [replay](../../live/live.rs) copies weights and moments out of private graph buffers. The session checks the loss count and clock, then binds the copied state to a new optimizer before publishing the complete transaction. A timing study must account for adoption, capture, and publication. These small MLP checks measure neither throughput nor policy quality.

## Continuing Learners

The [publication study](timing/README.md) separates the cost of rebuilding an optimizer from that of [reading each group](timing/window/README.md). The [launch traces](timing/window/profile/README.md) count synchronization and transfers. [One larger recording](timing/bound/README.md) tests whether binding a full block pays for the additional setup.

The [JAX comparison](timing/jax/README.md) follows each learner for 1,090 steps. [Arithmetic controls](timing/jax/arithmetic/README.md) isolate the effect of Adam bias correction and compare the graph with ordinary Burn updates.
