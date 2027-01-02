<!-- region TEMPLATE MANAGED -->

# Contributing

Follow the style guides in [`docs/style/`](docs/style/).
<!-- endregion -->

<!-- The channels for contributions and communication. By default, write: "Open an issue before adding a feature; pull requests are welcome for other changes." -->

Open an issue before adding a feature; pull requests are welcome for other changes.

<!-- Optional. Some exceptions. -->

## Table of Contents

<!-- Update based on the headings, and add anchors for easy reference. -->

- [Contributing](#contributing)
  - [Table of Contents](#table-of-contents)
  - [Architecture](#architecture)
    - [Layers and Code Map](#layers-and-code-map)
    - [Workspace and Benchmarks](#workspace-and-benchmarks)
  - [Development Setup](#development-setup)
  - [Workflow](#workflow)
    - [Sharing Measurements](#sharing-measurements)
  - [Decisions](#decisions)

## Architecture

<!-- The project hierarchy with text or diagrams and key concepts. -->

<!-- Optional. The code map. Where to start reading, and the main entry points by the names of Architecture, without the layout that `general.md` gives. -->

The core workspace covers learning and search without third-party dependencies. The `arbolearn-envs` crate provides standard tasks and workers. The optional `arbolearn-burn` and `arbolearn-device` crates provide neural learning and fixed-width search. Start with [`docs/architecture.md`](docs/architecture.md), which links to one specification per layer under [`docs/design/`](docs/design/) and mathematical derivations under [`docs/design/details/`](docs/design/details/). Every constant is tracked in [`docs/parameters.md`](docs/parameters.md), every open hypothesis in [`docs/open-questions.md`](docs/open-questions.md), and the milestone status in [`docs/staging.md`](docs/staging.md).

### Layers and Code Map

Each layer maps to a source module.

| Layer | Responsibility | Design Doc | Code Entry Point |
|---|---|---|---|
| Interaction and learning | Environments, collection, returns, replay, and evaluation | [Learning](docs/design/learning.md) | [`src/rl.rs`](src/rl.rs) |
| Planning from experience | Model fitting, search, and replay labels | [Planning](docs/design/planning.md) | [`src/rl/planning.rs`](src/rl/planning.rs) |
| Integer sampling | Mutable visit counts, bounded posterior queries, and exact ratios | [Usage](docs/usage.md#workspace-crates) | [`crates/sampling/src/lib.rs`](crates/sampling/src/lib.rs) |
| Finite tables | Transition laws, greedy sweeps, and exact screening | [Paired solver check](crates/bench/compare/partition/README.md) | [`crates/mdp/src/lib.rs`](crates/mdp/src/lib.rs) |
| Controller comparisons | Paired evidence, stopping criteria, and budget choices | [Validation](docs/performance/validation.md) | [`crates/validation/src/lib.rs`](crates/validation/src/lib.rs) |
| Standard environments | Native dynamics, task registry, worker sessions, and Gymnasium | [Environments](docs/design/environments.md) | [`crates/envs/src/lib.rs`](crates/envs/src/lib.rs) |
| Distributed learning | Parallel collection and synchronous optimization | [Workers and devices](docs/design/distributed.md) | [`RunnerPool`](src/rl/_runner/_batch/_pool.rs), [`Devices`](crates/burn/src/_parallel.rs) |
| Device search | Tables, recurrent models, and CPU and CUDA kernels | [Rust device search](docs/design/device.md) | [`crates/device/src/lib.rs`](crates/device/src/lib.rs) |
| Neural models | Discrete control, continuous control, and policy and value training | [Learning experiments](docs/performance/learning.md) | [`crates/burn/src/lib.rs`](crates/burn/src/lib.rs) |
| Runtime and drivers | Deterministic state machine (`step`, `resolve`, `outcome`) and batching loops | [`docs/design/runtime.md`](docs/design/runtime.md) | [`src/search.rs`](src/search.rs), [`src/driver.rs`](src/driver.rs) |
| Root | Gumbel sequential halving, stopping rules, and training target views | [`docs/design/root.md`](docs/design/root.md) | [`src/search/_root.rs`](src/search/_root.rs), [`src/search/_outcome.rs`](src/search/_outcome.rs) |
| Allocation | Visit packets, target trackers, and water-filling index rules | [`docs/design/allocation.md`](docs/design/allocation.md) | [`src/alloc.rs`](src/alloc.rs), [`src/search/_route.rs`](src/search/_route.rs) |
| Estimation and bounds | Child-recomputed values, variance tracking, and interval solving | [`docs/design/estimation.md`](docs/design/estimation.md), [`docs/design/bounds.md`](docs/design/bounds.md) | [`src/search/_backup.rs`](src/search/_backup.rs), [`src/search/_bounds.rs`](src/search/_bounds.rs) |
| Store | Arena graph with split edge statistics, Markov keys, and compaction | [`docs/design/graph.md`](docs/design/graph.md) | [`src/search/_store.rs`](src/search/_store.rs) |
| Model and interface | `Game`, `Utility`, path checks, and recurrent `ModelSearch` | [`docs/design/model.md`](docs/design/model.md), [`docs/design/interface.md`](docs/design/interface.md) | [`src/game.rs`](src/game.rs), [`src/search/model.rs`](src/search/model.rs) |

### Workspace and Benchmarks

The diagram shows how the library crate relates to the examples, benchmarks, and optional backends.

```mermaid
flowchart BT
    L[arbolearn crate]
    L --> A[crates/sampling/ arbolearn-sampling]
    L -. rl .-> M[crates/mdp/ arbolearn-mdp]
    M --> U[crates/numerics/ arbolearn-numerics]
    L -. learning or search .-> U
    V[crates/validation/ arbolearn-validation] --> L
    EX[examples/] --> L
    E[crates/envs/ arbolearn-envs] --> L
    D[crates/device/ arbolearn-device] --> L
    P[crates/device/python/ arbolearn-native] --> D
    N[crates/burn/ arbolearn-burn] --> L
    N -. examples .-> E
    N -. examples .-> D
    D -. examples .-> E
    B[crates/bench/runner/ arbolearn-bench] --> L
    G[crates/bench/go/] --> L
    C[crates/bench/compare/] --> L
    C -. measurements .-> S[archives/lab/othello/]
```

- Test games (`src/_testing/`): Small concrete and synthetic games compiled only under `#[cfg(test)]`, keeping the published library game-free.
- The [benchmark crate](crates/bench/runner/) (`arbolearn-bench`, unpublished) includes [tabular learning timings](docs/performance/learning.md#time-a-table-update) and a recurrent search worker. The [Go tools](crates/bench/go/) include Tromp-Taylor Go, random playouts, a GTP engine, `profile`, and `abtest`.
- The [comparison harness](crates/bench/compare/) measures Arbolearn, two other Rust crates, `mctx`, and OpenSpiel on Othello. Start with `mise run bench:compare -- -s -p strength -n 10 -l mcts` for a Rust-only check. The historical label `mcts` selects Arbolearn.
- The [Burn examples](crates/burn/examples/) train on CPU or CUDA. The [historical Go comparison](docs/verification.md#strength) used a separate engine and checkpoint that are not included here.

## Development Setup

<!-- Optional. What developers install by hand first. -->

Install Rust 1.91 or newer for the core and 1.95 or newer for Burn. Install `mise` for the repository tasks. On Linux the native build also needs a C linker. On Ubuntu, `build-essential` provides one. Check that `cargo`, `rustc`, and `cc` are available in the shell that runs the tests.

<!-- The commands that lead to one visible result, with what confirms that they worked. Outline any security considerations, if applicable. -->

Install project tools, initialize Git hooks and Vale styles, and build and test the root package examples.

```sh
mise install
mise run init
cargo test --examples
```

Run `scripts/check/learning --low-memory examples` to execute all nine CPU examples, including training and planning. Run `scripts/check/learning native` to test the workspace and its examples. Use `gym` for the optional Python adapter, `cpu` or `cuda` for both backend crates, `pair` for a two-GPU comparison, or `bindings` for the [installed Python extension](docs/design/device.md#call-rust-from-python). The backend checks verify that a standalone learner enables only the `arbolearn/rl` feature and its dependencies before building tests with search enabled. See [the benchmark report](docs/performance/standard.md) for requirements and results.

Run [the core and optional Burn checks](docs/performance/learning.md#reproduce-the-checks). The root workspace builds without Python, GPU drivers, or tensor libraries. Run `scripts/check/learning crates` for formatting and `cargo clippy` across the workspace, Burn, the device library, Python bindings, and the comparison harness. This also checks isolated core features, a standalone CPU learner, and both settings of the optional worker pool. Install the build dependencies of the optional projects first. Use `scripts/check/learning cuda` on a CUDA host for the GPU implementations.

## Workflow

<!-- One ordinary change from local testing through checks and pull request to release, naming only the steps of this project. -->

<!-- Optional. The rules that a change could break without a test failing, and what breaks. -->

Add a regression test that fails before the change. When routing or backup changes, compare the rules and model searches on the same tree; their drivers share [the batch scheduler](src/driver/_batch.rs). The [verification plan](docs/verification.md) lists the exact oracles and statistical benchmarks.

Run the project formatters, linters, checks, and tests before opening a pull request. The Cargo commands here cover the root workspace. Check the separate workspaces below when changing them.

```sh
mise run fmt
mise run lint
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --examples
cargo doc --workspace --no-deps
```

Run `mise run test:rust && mise run coverage` to reproduce the Rust coverage checks in `mise run ci`. The second command reads the instrumented test results from the first. The [workspace settings](.config/mise/conf.d/workspace-coverage.toml) set floors for the core and benchmark packages. Run `scripts/check/learning coverage` on the same instrumented results to check the 90% floor for `arbolearn-envs` separately. Raise each floor when new tests lift coverage consistently. The Burn and device crates, Go tools, comparison harness, and Python code are outside this Rust workspace.

The [benchmark manifest](crates/bench/runner/Cargo.toml) lives alongside the worker and its integration tests. Keep the comparison sources in a sibling directory. This lets the coverage tool assign the examples in the [root manifest](Cargo.toml) and the [validation manifest](crates/validation/Cargo.toml) to their own packages.

The core workspace builds with an empty Cargo cache. The [Go player](crates/bench/go/) uses [go-game](https://github.com/ciuzhienki/go-game). The comparison harness and the device and Burn examples use [`othello`](https://github.com/ciuzhienki/othello). Each manifest pins a Git revision. Run the two fetch commands once on a connected host. Transfer the Cargo cache to each additional machine or run the fetch commands there. Update the three Othello revisions together and check the example in both accelerator workspaces after a change.

```sh
cargo fetch --manifest-path crates/bench/go/Cargo.toml --locked
cargo fetch --manifest-path crates/bench/compare/Cargo.toml --locked
cargo test --manifest-path crates/bench/go/Cargo.toml --offline --locked
```

After changing the [comparison harness](crates/bench/compare/), run its Rust tests. Test the [paired study](docs/paired-benchmarks.md) on synthetic inputs. With the `tests` package, the `othello` group, and the [historical source revision](crates/bench/measurements/README.md#test-data) available locally, use `mise run review:study` to rebuild the published comparisons.

```sh
cargo test --manifest-path crates/bench/compare/Cargo.toml
mise run test:study
```

Use these scratch runs to compare the working tree with `HEAD` on 1,000 solved Othello positions. Replace `HEAD` with another revision you have locally to replay an earlier measurement. The library IDs match the [historical records](crates/bench/measurements/samples.md) (`bench/compare/data/benchmarks.json` in the archive).

```sh
scripts/bench/compare -s -p strength -l mcts -l mcts-puct -l mcts-uct
scripts/bench/compare -s -c HEAD -p strength -l mcts -l mcts-puct -l mcts-uct
```

With `-s`, the script streams records to standard output and leaves the saved measurements intact. Add `-n 10` for a quick check. Without `-s`, it measures a committed library revision (`HEAD` by default) with the current harness. It records both revisions, the measured executable and lock file digests, and the compiler version in `build.txt`. Each record identifies the harness separately. The `+dirty` suffix on its revision flags local changes to the measurement code. Rust-only runs skip Python setup.

Each saved run gets a new directory under `archives/lab/othello/`. It contains the positions, `build.txt`, and the individual observations in `records.jsonl`. A successful run also produces `benchmarks.json`. The collector rejects duplicate measurements, mixed machines or harnesses, and inconsistent numbers of solved positions. This keeps short tests separate from historical results. Use `-k` to pin a timing to a specific CPU. The default is the first CPU available to the process.

The default comparison uses CPU implementations. The script uses `uv` to install the [Python requirements](crates/bench/compare/python/requirements/cpu.txt) for `mctx` and OpenSpiel. Select `-l mctx-gpu` for a separate GPU timing on a CUDA host. The [GPU requirements](crates/bench/compare/python/requirements/cuda.txt) add CUDA support to the same JAX version.

### Sharing Measurements

Identify each test machine by its ID in the [hardware table](crates/bench/measurements/hardware.md). Record its architecture, processor model, and GPU there. With each study, record the toolchain, build flags, workload, synchronization points, and any resource contention that might affect the result. Remove hostnames, provider names, account details, access instructions, absolute paths, and session logs from reports and compressed attachments before sharing them.

Keep all test and experimental data outside Git. This includes seeds, regression fixtures, measurements, and result tables of any size. Commit the protocols, reproduction scripts, provenance manifests, and checksums. Generate small test inputs in code so a fresh checkout can build and run ordinary tests offline.

Keep local copies under `archives/lab/` and back them up separately. Group records by experiment. Record the sizes, SHA-256 digests, environment, source revision, and reproduction commands in the [measurement catalog](crates/bench/measurements/README.md). For uncommitted work, use the actual source digest and leave the commit field empty. Preserve the paired inputs needed to check each comparison, as in the [Othello study](docs/paired-benchmarks.md).

A research snapshot has four packages, `tests`, `search`, `learning`, and `execution`. To review earlier work, start with the [test data guide](crates/bench/measurements/samples.md). Use `python3 -EsB scripts/data fetch --all` for the whole collection. To import selected inputs, see the [download options](crates/bench/measurements/README.md#release-and-privacy).

The data tools in `scripts/data/` belong to the template, and [their guide](docs/style/data.md) explains the catalog and how to add, publish, and fetch a group. `scripts/measurements.py` adds what only this project has: the recorded names and digests of the historical studies, their source revisions, and their offline reviews. Run `mise run data publish` to build the four packages in `dist/data/`, and add `--upload` on the pushed revision to publish them.

Run `python3 -BS scripts/measurements.py audit` to check file sizes and tracking status before staging. Run `python3 -BS scripts/measurements.py check` before committing.

Record each experiment patch and its base commit in [`patches.tsv`](crates/bench/compare/patches.tsv), then run `scripts/test/patches`. To export the matching sources, use `scripts/test/patches --export <new-directory> <patch>` with the repository-relative patch path. Omitting the path selects the original CubeCL study before the move to `crates/`.

## Decisions

<!-- The few choices that a newcomer would question, each with its problem, the rejected alternative, and the trade-off. By default, write: "There are none so far." -->

- Packets instead of one leaf per iteration: Batching a neural evaluator needs many leaves per step, and virtual loss buys them with a bias and a constant. Routing `k` visits against a frozen snapshot keeps `k = 1` identical to the classic loop and removes the constant, at the cost of a gap to the sequential loop, which [`docs/design/allocation.md`](docs/design/allocation.md#packet-size) measures and bounds.
- A graph instead of a tree: Transpositions waste search in Go and Othello, but naive sharing is unsound. Separate edge and node statistics, with values recomputed from children, make sharing sound at the cost of a key that the game must declare correctly, including rules that depend on history.
- One thread per tree: Shared-tree threads add contention and nondeterminism while the device sets the pace. Parallelism comes from many trees and from parallel encoding, at the cost of relying on cheap routing for deep games such as Go.
