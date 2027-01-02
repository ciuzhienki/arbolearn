# Optimizer State on the Device in Burn 0.22.1

[The candidate](parameter-state.patch) adds two typed operations on existing per-parameter state. It is an upstream experiment. The framework still uses the published optimizer. No change has been submitted upstream.

## Public API Limits

In `burn-optim/src/optim/module/module_optimizer.rs`, `ModuleOptimizer` owns a private map from `ParamId` to the cached optimizer, clipping configuration, module path and `DynState`. Cloning the optimizer shares erased states through `Arc`. `DynState::downcast` and `DynState::downcast_ref` require an existing handle. They panic on a type mismatch. A caller cannot get the handle from the map.

`ModuleOptimizer::to_record` invokes `state_flatten`. The derive in `burn-derive/src/record_state/mod.rs` calls `clone().into_data()` for each tensor. `load_record` reconstructs tensors on the default device and matches groups using saved paths. The next step can migrate the state again. For ordinary f32 Adam with two moments and P coordinates, one export materializes 8P bytes of moment data. This is a payload calculation. It does not predict latency or the number of device synchronizations.

A synthetic `step` would take the ordinary gradient path. The mapper can migrate tensors and apply clipping before invoking the optimizer, and the optimizer callback does not receive the parameter ID. Installing an optimizer via `with_group` clears matching state. A custom owner of all moments would also need to preserve routing, checkpoint, and clone semantics.

## Candidate API

```rust
// Called from a typed module visitor with p: &Param<Tensor<D>>.
let saved: Option<&AdamState<D>> = optimizer.parameter_state(p);
let result: Result<(), AdamState<D>> = staged.replace_parameter_state(p, replacement);
```

`parameter_state` borrows the current state. `replace_parameter_state` moves in a replacement and returns the supplied value on rejection. Both require a matching ID, rank, and concrete state type. They leave the selected optimizer, path, and clipping intact. An absent state stays absent. There is no mutable access to the erased container or its routing metadata.

The state type alone cannot identify which settings the optimizer uses. The caller must also validate layout, device, moment shapes, counters, and any other invariants of the optimizer. A single successful replacement is visible immediately. For all-or-nothing updates, clone the optimizer, write fresh states into that branch and commit the entire branch only after every check succeeds. Never modify shared tensor storage in place.

## CPU Replication

The tests ran on Ubuntu 24.04.5 (x86-64) with one vCPU and no swap. The toolchain used `rustc` 1.101.0 (4fe83d837) and Cargo 1.101.0 (6b5fa4792). Tests used the Flex CPU backend and one test thread. Reversing and reapplying the API patch in the same source tree verified the two module files against [before](before.sha256) and [after](after.sha256) digests.

| Check | Published Implementation | Candidate |
| --- | ---: | ---: |
| Library tests with Flex | 131/131 | 133/133 |
| LSTM integration with Flex | 2/2 | 2/2 |
| [External API probe](public-state.rs) | API absent | 1/1 |
| Added tests with `std` and Flex only | API absent | 2/2 |
| Library check with `std` only | Unmeasured | Passed |
| Library check with tracing and Flex | Unmeasured | Passed |
| Library documentation with Flex | Unmeasured | Passed |
| Library check with all defaults off | 6 errors | Same 6 errors |

The external caller uses a single state type for parameters of different ranks. The test fails if a call triggers a clone, serialization, deserialization, or device migration. It verifies a shared borrowed state, rejection of the wrong rank, recovery of the rejected value, preservation of a sibling parameter, and isolation of a staged write. The two library tests cover real Adam moments, missing IDs, mismatched types, group clipping, snapshot isolation, and the next ordinary optimizer step.

The bare build lacks `lr_scheduler`, two `vec!` imports, and three `String` names. The ordered error headings matched before and after the patch. Runtime tests require an explicit backend. Without Flex, the added tests and the existing optimizer round-trip test stop at `Device::default()`.

## Reproduce

Run in a new working directory with the files from this archive, stable Rust, GNU patch, and the standard Linux build tools.

```sh
curl -fsSL https://static.crates.io/crates/burn-optim/burn-optim-0.22.1.crate \
  -o burn-optim-0.22.1.crate
bash verify.sh burn-optim-0.22.1.crate trial
```

[The script](verify.sh) verifies the crate checksum before extraction and uses private Cargo and target directories. The published manifest drops the workspace-only `burn-nn` test dependency. The [manifest](published-test-dep.patch) and [lockfile](published-test-lock.patch) adjustments restore the pinned test dependency and `burn-linalg` at 0.22.1. Only the API patch belongs in a Burn source review. Add `--prepare-only` to prepare the source without running Cargo. The script prints the known bare-build failure alongside the successful tests and compares both implementations before accepting that failure.

## Requirements for a Training Experiment

Keep the current live-gradient path for unknown optimizer groups, clipping, nonuniform clocks, `AMSGrad`, missing state, or incompatible devices. With a known uniform optimizer and a complete resident schedule, map each trained parameter in optimizer order. Stage the online weights, actual target, and both moments independently. Compute bias correction and target sync from absolute clocks. The original group recorder starts at zero and initializes its target from the online model, which is valid only for a fresh fit.

Reuse the existing gradient and optimizer computation. Captured banks are private and can be overwritten by later replays. Commit independently owned outputs after synchronization and finite checks, with the model, target, optimizer, and clocks swapped together. These CPU tests establish API semantics. They do not measure GPU transfers or prove that a wider capture can offset its copies, extra memory, and setup. Keep the candidate optional until matched warm-start measurements on several networks justify it.

## Continuing a Resident Fit

[Stage the continuation experiment](live/README.md) with the new `--library-only` preparation mode to apply the API and skip test-only dependency edits. The [A16 measurements](../../../../../docs/performance/burn/profiling/a16-live-groups/README.md) compare grouped state import and publication with the existing gradient path and with JAX. The main workspace still builds against the published optimizer.

The [published API experiment](published/README.md) uses one optimizer group per parameter. Adopting a trained learner reads Adam history to the host once. Subsequent groups bind device tensors using a metadata template. The [A16 comparison](../../../../../docs/performance/burn/profiling/a16-live-groups/published/README.md) checks both paths on the same two MLP workloads. [Sample GPU memory separately](published/README.md#sample-gpu-memory-separately) to keep polling outside the timing runs.
