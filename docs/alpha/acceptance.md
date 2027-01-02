# Alpha Acceptance Results

The first section describes the current package. The remaining sections record earlier packages. Compare their checksums before using a result.

## Source Preview Without Experimental Archives

On 29 December 2026 UTC we separated the [measurements](../../crates/bench/measurements/README.md) from the [ordinary source package](validation.md#assemble-a-local-source-package). The new source archive contains 1,554 regular files in 3,429,812 compressed bytes. Its SHA-256 is `8e3ac52b08278d95abf8b8f93b081156eb6c7dd5db92b5badce3e2747942b8e6`. A second packager that streams the files reproduced the same bytes. The packager verified 89 main, 31 device, and 20 Burn Cargo targets.

The [extracted copy](validation.md#verify-an-extracted-copy) used Rust 1.101.0 and locked offline dependencies. Counts refer to test executions. The workspace runs included all default targets, followed by documentation tests.

| CPU | Workspace | Targets Passed | Documentation Passed | Ignored | Failed |
|---|---|---:|---:|---:|---:|
| x86-64 | Main | 2,293 | 179 | 187 | 0 |
| x86-64 | Device | 542 | 26 | 11 | 0 |
| x86-64 | Burn | 371 | 2 | 0 | 0 |
| AArch64 | Main | 2,292 | 179 | 187 | 0 |
| AArch64 | Device | 535 | 26 | 8 | 0 |
| AArch64 | Burn | 371 | 2 | 0 | 0 |

The x86-64 total was 3,413 passes and 198 ignored cases. The Arm total was 3,405 passes and 195 ignored cases. Outside the documentation both architectures passed 3,198 shared cases and marked the same 195 as ignored. Architecture conditions account for eight additional passes and three ignored cases on x86-64. On each CPU one of the five Burn recovery tests ran itself three more times in child processes. Those checks passed and are excluded from the totals.

The Arm run used [HW1](../../crates/bench/measurements/hardware.md) with binaries built on x86-64 using Zig 0.17.1. We removed local paths during compilation and set paths for child programs relative to the test directory. A Burn Othello test on Arm checked a path with an empty `Cargo.toml`. The build checked the actual manifest on x86-64. Of the 207 shared documentation tests, 206 ran binaries on Arm. The remaining test checked that the compiler rejected the example.

A separate checkout without the measurement cache passed 2,143 workspace tests on x86-64 with 83 ignored, then 24 tests in `crates/bench/compare` with 12 ignored. The regular workspace command includes documentation tests and omits the separate run of all example targets in the table above. These were locked offline Cargo runs with dependencies already cached. The [ordinary study checks](../../scripts/test/archive) use compact inputs. The full review and study packager report the missing datasets in that checkout.

The [optional Python bindings](../../crates/device/python/pyproject.toml) were built offline from the checkout with `maturin` 1.17.1 and Python 3.12.12 on x86-64. A fresh environment without NumPy or JAX passed 210 tests and skipped 69. A second environment with NumPy 2.5.5 and JAX 0.12.1 passed 794 and skipped 15. Both [runs](../../scripts/check/learning) include the same 59 budget checks. In each environment 5,760 native CPU searches agreed with Rust. Neither run had an experimental archive.

Seven independent consumer projects made 18 successful offline calls on x86-64. The examples covered the linear prediction of 11, all 128 braking stops, and three exact distillation scores of 0.729766. The [recovery tests](../../crates/burn/tests/resume.rs) passed all five cases. A separate process refused a model with the wrong hidden width and resumed one with the correct width. The largest weight difference after 64 more updates was zero.

## Workspace Migration and Experiment Follow-Up

On 29 December 2026 UTC the source archive contained 1,582 regular files, with SHA-256 `c6726b3617234a611028a9014e3d393f727349c069cd63b5b955879acac704ab`. The preview keeps Burn, device, environments, and validation under `crates/`. The [packager](../../scripts/package-alpha.py) checked 89 main, 31 device, and 20 Burn Cargo targets. A second build produced the same archive byte for byte.

The [extracted copy checks](validation.md#verify-an-extracted-copy) ran offline on x86-64 CPU with Rust 1.101.0 and separate, initially empty target directories. All three workspaces used their locked dependencies. Counts are test executions.

| Workspace | All Targets Passed | Documentation Passed | Ignored | Failed |
|---|---:|---:|---:|---:|
| Main | 2,281 | 179 | 176 | 0 |
| Device | 542 | 26 | 11 | 0 |
| Burn | 369 | 2 | 0 | 0 |
| Total | 3,192 | 207 | 187 | 0 |

An independent application used the extracted README's dependency declarations and copied examples. The linear prediction was 11, the MLP resumed with zero weight difference, braking reached 128 of 128 stops, and all three exact distillation scores rounded to 0.729766. Its three [recovery tests](../../crates/burn/tests/resume.rs) passed, including a [file exchange between processes](../../crates/burn/tests/resume/process.rs) covering six checkpoints.

A separate release build of the main workspace in the checkout also passed 2,281 tests and ignored 176 across the same 80 test programs. All 19 release-mode [generalization tests](generalization.md#regression-coverage) passed with ignored cases enabled. The checkout passed the nine CPU examples, the optional fast CPU checks, and the archive audit of that revision. For the [current full audit](validation.md#check-a-working-tree) use `scripts/test/archive --full` with the attachments and Git history. The planner matched 26,640 first actions and maximizing sets. The audit includes the [sustained target periods](../../crates/bench/compare/training/quality/refresh/periods/README.md) and [slippery cliff](../performance/generalization/transfer-budget/slippery/README.md). These runs overlap the table above. The AArch64 and GPU checks below refer to earlier archives.

## Arbolearn Source Preview

On 28 December 2026 UTC, the source preview archive contained 1,574 regular files. Its SHA-256 was `1724fd3483afcdc42809777dc16664fa6d0f473f847b48971ccaf2c11ab4c562`. Use the [extracted copy checks](validation.md#verify-an-extracted-copy) to repeat the first row below.

| CPU Run | Passed | Ignored | Coverage |
|---|---:|---:|---|
| x86-64, Rust 1.101 | 3,392 | 182 | Fresh offline builds of the extracted main, device, and Burn workspaces. All targets and documentation tests. |
| AArch64, Rust 1.100.1 | 2,142 | 83 | Core tests and documentation from the same archive |
| x86-64, release | 3,631 | 180 | Rust 1.101. Main workspace, examples, RL alone, and validation with tuning. |
| AArch64, release | 3,629 | 180 | Rust 1.100.1 for `aarch64-unknown-linux-musl`. Main workspace, examples, RL alone, and validation with tuning. |
| x86-64, Rust 1.91 | 4,833 | 173 | Direct unit test builds from the archive, without Cargo development dependencies. Six combinations from no features to the default set. |
| CPU backends | 1,425 | 22 | Device and Burn checks in the checkout |
| Fast CPU | 356 | 1 | Optional kernels and execution plans in the checkout |

Rows overlap. Both release rows cover the Cargo test groups in the [native checks](validation.md#check-a-working-tree). The x86-64 builds ran an additional AVX test in two feature configurations. The first row includes 2,278 main workspace tests, 542 device tests, 365 Burn tests, and 207 documentation tests. Independent packages built against the extracted sources. A Rust 1.91 consumer used just the learning feature and predicted 11. A Rust 1.95 consumer ran the three neural examples and the [replay recovery test](../../crates/burn/tests/resume.rs).

The [nine CPU examples](../../README.md#quick-start) ran again. Short-horizon delivery earned 1 with immediate selection and 3 with search. The MLP reduced test MSE from 0.138129 to 0.000947. After 32 more updates, restored and uninterrupted runs had identical weights. Double DQN reached 128 successful stops out of 128 after 2,340 updates. The exact 100-step success probability in the distillation example rounded to 0.729766 for all three policies.

The x86-64 release build reproduced all 896 rows of the [14-task panel](generalization.md) and all 384 rows of its belief checks. Increasing the budget from 1 to 32 visits improved the score in 257 of 448 pairs, left 155 unchanged, and lowered 36. The release tests for that example passed with the full panel enabled.

Both CPU architectures reproduced the same 290,188 [action readouts](../../crates/bench/compare/settled/readout/run.py) bit for bit. Five CUDA configurations passed `cargo check --all-targets`. This check covers compilation only. The [GPU measurements](evidence.md) and device runs below predate this archive.

The optional Python 3.12 bindings ran in a fresh environment without NumPy or JAX. They reproduced 5,760 searches from the Rust reference. A second environment with NumPy 2.5.5 and JAX 0.12.1 discovered 800 tests across the comparison, bindings, and accelerator suites. It skipped 15 and passed the rest.

### Supervised Training

The [single-CPU comparison](../../crates/bench/compare/training/supervised/alpha/README.md) ran again with a worker built from this archive. All 288 pairs reproduced the original numerical checks. At update 33, 140 of 144 cases still passed. At update 129, 124 still passed. The same five wide inputs failed across two Rust paths and two ways of waiting for updates. All held-out classification labels still agreed.

The [derivative check](../../crates/bench/compare/training/supervised/alpha/gates/README.md) reproduced all 24 diagnostic records. Supplying the same integer powers for Adam corrected the failures in that check. The main comparison kept native JAX settings. The archived timing tables describe their original run.

## Original Source Preview

The results below describe the original source preview, tested on 28 December 2026 UTC before the rename to Arbolearn. The checksum, file counts, Cargo targets, test counts, and example outcomes in these sections belong to that package. For instructions see [verification](validation.md). Use the separate [performance evidence](evidence.md) for timings, JAX comparisons, and policy failures.

### Package and Dependencies

The original archive contains 1,573 regular files. Its SHA-256 is `9cef9204911b84c4babe87160fb6c87f6cdaae76ed82bbae40bd2256c246c257`. An export from the Git index reproduced the same archive on the same host. Compression libraries can change the digest. Compare a downloaded copy to its accompanying checksum.

The working tree, staged export, and extracted archive exposed the same 89 Cargo targets in the main workspace, 31 in the device workspace, and 20 in the Burn workspace. Independent consumers built the learning example on Rust 1.91 and the neural examples on Rust 1.95. The core has no external dependencies. The runtime audit found no dependency on Python in the selected Rust libraries, including their CUDA configurations.

The [extracted copy checks](validation.md#verify-an-extracted-copy) ran offline from the final archive on x86-64 with Rust 1.101, one build job, and empty build directories. Across the four commands, 3,176 tests passed, 182 were ignored, and none failed. The passes include 2,270 workspace tests, 179 documentation tests, 542 device tests, and 185 Burn tests. The delivery example also ran from the extracted directory.

### Quick Start

The [nine examples](start.md) ran with their generated data. The first six use the core and environments on a CPU. The last three ran both on a CPU and on an A16. These are checks on individual runs. Different arithmetic can affect the training trajectory.

| Example | Observation |
|---|---|
| Regression | Mean absolute error of 0.21 minutes on three test trips |
| Classification | 60% accuracy on 100 observations. Expected cost selection reduced observed mean cost from 0.80 to 0.71 with a paired standard error of 0.10. |
| Clustering | Two centers with four and five samples after the online updates |
| Bandit | Mean reward rose from 0.493 to 0.895 over 4,000 fresh draws |
| Take-away | The planner took two stones |
| Delivery | Immediate selection earned 1. Search loaded the van first and earned 3. |
| MLP checkpoint | CPU test MSE fell from 0.138129 to 0.000947. GPU test MSE fell from 0.138085 to 0.000949. After 32 further updates the restored and uninterrupted runs had a maximum absolute weight difference of zero on each backend. |
| Double DQN | Both backends went from 0 to 128 successful stops in 128 trials after 2,340 updates. Mean reward was 1.748612 on CPU and 1.742357 on GPU. |
| Search distillation | After 1,024 decisions the loss fell from 1.6596 to 0.2153. On both backends the exact 100-step success probabilities for value iteration and the network with and without search all rounded to 0.729766. |

The [separate recovery test](../../crates/burn/tests/resume.rs) fills a replay buffer past its capacity, restores a checkpoint with pending updates, and checks four more updates across two target refreshes. The caller must preserve replay, environment state, and random streams separately from the learner checkpoint.

### Regression Runs

Counts refer to test executions. Suites overlap across features and machines. Ignored tests are outside each reported count of passes. The two release builds used fresh target directories. Only comment wrapping changed in the packaged Rust sources after those builds.

| Run | Passed | Ignored | Coverage |
|---|---:|---:|---|
| x86-64, Rust 1.101 | 3,629 | 180 | Release workspace, examples, docs, tuning, RL alone, and the full task panel |
| AArch64, Rust 1.100.1 | 3,628 | 180 | Same groups plus a debug Burn recovery test. Two x86 test executions do not apply here. |
| x86-64, Rust 1.91 | 2,162 | 113 | Direct optimized test builds with no features, learning, search, or both. This bypasses Cargo development dependencies. |
| x86-64 device tests | 1,678 | 33 | Device tests in multiple feature configurations |
| CPU backends | 1,420 | 22 | Device and Burn checks, including replay recovery |
| Fast CPU | 351 | 1 | Optional kernels, planning, and Othello |
| A16, Rust 1.101 | 693 | 44 | CUDA device library, integration tests, and Othello |
| A16, Rust 1.101 | 188 | 1 | Burn with CUDA and search, including recovery, parallel training, and docs |

A separate x86-64 run checked core feature selection, independent consumers, and the six core examples on Rust 1.91. The x86 and ARM release builds independently reproduced all 896 rows of the [14-task panel](generalization.md). The [planner check](../../crates/bench/compare/training/quality/repeat/README.md#reproduce) gave identical results on Rust 1.91 and 1.101.

The optional Python 3.12 bindings ran both without NumPy and JAX and with them. The latter suite discovered 804 tests, skipped 15, and checked 5,760 native CPU searches against Rust. These tests do not cover a pair of GPUs.

### Accelerator Dependencies

The first A16 run passed the ordinary CUDA tests and failed 34 experimental library tests and 14 Othello tests. On a second A16 the loader could not open `libcudnn.so`. The same convolution check failed before installing cuDNN and passed after making version 9.29 visible to both loader names. The test executable retained the same SHA-256. All 48 previously failing tests passed on the second run.

With `profile-rolling,resident,cube-lt,mlp-plan` and no default features, 366 library tests, one checkpoint test, 112 Othello tests, and 12 control tests passed. The library skipped 17 tests in that run. Enabling `cube-dnn` as well gave 373 passes and 17 ignored tests in the overlapping library suite. Separate runs of two ignored checks passed on this GPU. They covered stream ordering and the `cuBLASLt` bias operations with and without ReLU. The graph, gradient, and matrix product examples ran separately. These checks cover correctness on one GPU. They do not certify stable timings or long-run agreement with JAX.

### What the Checks Cover

- The Rust checks covered formatting, Clippy with warnings denied, and documentation for the core and selected backends. Developer tools and optional bindings have separate dependencies.
- The offline archive audit at that time ran 103 Python tests, replayed published failures, and checked the Rust planner against frozen values. The [current audit](../../scripts/test/archive) needs `--full` for replay. The [target check](validation.md#assemble-a-local-source-package) covers Cargo entry points. Building the extracted package also checks referenced source modules and test data.
- Prose checks passed on the alpha documentation. A wider Vale scan still reports wording and comment layout issues in Rust sources and archived protocols. Historical experiments use digests and source patches. Changing the archived text would invalidate those records.
