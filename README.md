<!-- region TEMPLATE MANAGED -->
<!-- endregion -->

# Arbolearn

<!-- Optional. A banner and badges. -->

<!-- The project description. -->

A Rust framework combining machine learning and generalized Monte Carlo tree search to make decisions on CPUs and GPUs.

<!-- Optional when this is a supporting repository. The 2 to 5 ideas that the project rests on, each a plain sentence on what it does and by which means. -->

- **Generalized search.** Arbolearn treats fixed action scores, one-step lookahead, and deeper Monte Carlo tree search (MCTS) as [cases of the same calculation](docs/design/equivalence.md). A fixed score ends a branch. Each step back toward the root adds the immediate reward to the discounted value of what follows.
- **Search and learning work together.** A model can predict what happens next and guide which actions MCTS explores. The search results can then teach the model which actions to favor and what return to expect.
- **Run on a CPU or a GPU.** The Rust core runs on a CPU without external dependencies. The experimental Rust device planner can search many trees at once on a GPU.

This is an early preview. See [what is stable and what is experimental](#stable-and-experimental-parts).

<!-- Optional. Major platform constraints. -->

## Table of Contents

<!-- Update based on the headings, and add anchors for easy reference. -->

- [Arbolearn](#arbolearn)
  - [Table of Contents](#table-of-contents)
  - [Background](#background)
    - [CPU, GPU, and JAX](#cpu-gpu-and-jax)
    - [Stable and Experimental Parts](#stable-and-experimental-parts)
    - [Related Projects](#related-projects)
  - [Install](#install)
  - [Usage](#usage)
    - [Quick Start](#quick-start)
    - [Search with JAX](#search-with-jax)
    - [Experimental Data](#experimental-data)
    - [Learn More](#learn-more)
  - [Maintenance](#maintenance)
  - [Contributing](#contributing)

## Background

<!-- Optional when this is a supporting repository. Why the project exists, and when to choose the closest alternatives instead. -->

<!-- How this project works. The mental model that users need, with a small example or diagram, and the terms that Install and Usage rely on. Internal architecture belongs in `CONTRIBUTING.md`. -->

The name combines *arbor*, Latin for tree, with *learn*. A model can guide search, and search can provide examples for training.

```mermaid
flowchart LR
    M[Model or policy] -->|guides| S[Tree search]
    S -->|chooses actions| E[Environment]
    E -->|gives rewards| L[Learning]
    S -->|gives better targets| L
    L -->|updates| M
```

The [delivery example](examples/delivery.rs) illustrates how search depth changes the decision. Looking only at immediate rewards favors taking 1 now. Looking ahead reveals that spending 1 to load the van unlocks a delivery worth 4.

You can also use either half alone. Search can use the rules of a game, and training can use existing data.

### CPU, GPU, and JAX

Start with the pure Rust core on CPU. It needs no Python installation or external runtime. Choose an accelerator when the workload benefits from it.

| Execution Path | Use It For |
|---|---|
| Rust core | Learning and flexible tree search on a CPU, with no external dependencies |
| Rust with [Burn](https://github.com/tracel-ai/burn) | Training neural networks on a CPU or an NVIDIA GPU |
| Rust device search | Searching large batches of trees on a CPU or an NVIDIA GPU |
| [JAX research reference](research/jax/README.md) | Checking search results, comparing performance, and testing compiled JAX transitions |

The [Rust and JAX comparison](docs/performance/rust-jax.md) covers precision, warm latency, startup, memory, and when to use specific training engines. The Rust libraries run without JAX or Python. Building Rust GPU programs requires the corresponding device libraries.

### Stable and Experimental Parts

**Stable** parts are recommended for use, though their interfaces can still change during the preview. **Experimental** parts work under limited conditions and need more testing. **Research** parts are ideas under study, with no proven general benefit.

| Area | Stable | Experimental | Research |
|---|---|---|---|
| Search | Tree search with known rules or a learned model | Reusing a tree with different scoring rules | Automatic search budgets, learned scoring |
| Reinforcement learning | Environments, tabular methods, replay | Actions that last several steps | Learning new skills |
| Machine learning | Linear regression, linear classification, K-means | Training for several goals at once | Choosing which data to label |
| Neural networks | Basic feed-forward networks, Double DQN, learning from search | Residual networks, training on several devices | Optimizers specialized for one network layout |
| Backends | Rust on a CPU | GPU execution and the native Python extension | JAX comparisons and compiled transition experiments |

Unless noted, these entries refer to Rust on a CPU. See the [detailed list](docs/alpha/README.md#what-to-use) and the [evidence and open problems](docs/progress.md).

For a finite model, [`Mdp::value_iteration`](src/rl/mdp/_lookahead.rs) can skip losing actions once it proves that the winner stays ahead. The [CPU comparison](crates/bench/compare/compute/width/screening/permanent/README.md) covers the default, fixed full scans and explicit one-step screening.

### Related Projects

Arbolearn learns from these projects and compares its results with several of them:

- **[JAX](https://github.com/jax-ml/jax) and its libraries.** [Mctx](https://github.com/google-deepmind/mctx) is the closest reference for batched tree search. [RLax](https://github.com/google-deepmind/rlax) is the reference for reinforcement learning returns. [Pgx](https://github.com/sotetsuk/pgx) supplies the Othello game for some benchmarks.
- **Game search.** [KataGo](https://github.com/lightvector/KataGo) and [Leela Chess Zero](https://github.com/LeelaChessZero/lc0) inform graph search and batching. [OpenSpiel](https://github.com/google-deepmind/open_spiel) informs the handling of game rules and hidden information.
- **Learning with search.** [LightZero](https://github.com/opendilab/LightZero) and [MiniZero](https://github.com/rlglab/minizero) are references for training with AlphaZero and MuZero methods.
- **Rust foundations.** [Burn](https://github.com/tracel-ai/burn) provides neural networks, and [CubeCL](https://github.com/tracel-ai/cubecl) compiles the Rust search code for NVIDIA GPUs.

If your whole project is already in JAX and you only need batched search, start with Mctx. The papers behind the algorithms are in the [bibliography](docs/references.bib).

<!-- Optional. Cite test results or other evidence under `docs/` to demonstrate the project's advantages. -->

## Install

<!-- Optional. What readers install by hand first. -->

Install a recent stable [Rust toolchain](https://rustup.rs/). The core needs Rust 1.91 or later, and the Burn examples need 1.95 or later.

<!-- The commands that lead to one visible result, with what confirms that they worked. Outline any security considerations, if applicable. -->

Add Arbolearn to your project's `Cargo.toml` to pull the library directly from GitHub. For integer sampling, finite Markov decision processes, standard environments, or controller comparisons, you can also select an [individual crate](docs/usage.md#workspace-crates).

```toml
[dependencies]
arbolearn = { git = "https://github.com/ciuzhienki/arbolearn.git" }
```

To try the delivery example, clone the repository and run it with Cargo.

```sh
git clone https://github.com/ciuzhienki/arbolearn.git
cd arbolearn
cargo run --locked --example delivery
```

A van can take a small job now, or pay to load a larger one first. Looking one step ahead earns 1. Tree search plans further and earns 3.

## Usage

<!-- The few common use cases in the order that readers meet them, each in a subsection if there are several. Link to `docs/` or the help output for the rest, without repeating examples or listing every option. Outline any security considerations, if applicable. -->

### Quick Start

Run these examples from the repository root. They run on a CPU and generate their own data.

| Goal | Command |
|---|---|
| Search for a winning move | `cargo run --example take_away` |
| Learn from rewards | `cargo run --example bandit` |
| Classify data | `cargo run --example classification` |
| Group data without labels | `cargo run --example clustering` |
| Train a neural network | `cargo run --manifest-path crates/burn/Cargo.toml --example fit` |
| Teach a network with search | `cargo run --manifest-path crates/burn/Cargo.toml --example distill -- --local` |

Run all nine CPU examples with `scripts/check/learning --low-memory examples`.

### Search with JAX

To compare a search with the [independent JAX reference](research/jax/README.md), use Python 3.12 or later with [JAX installed for your device](https://docs.jax.dev/en/latest/installation.html). Install the reference from the repository root. Select it explicitly with `--backend jax`.

```sh
python -m pip install ./research/jax
python examples/accelerator/take_away.py --backend jax --device cpu
```

Change `cpu` to `gpu` to run on a GPU. The [accelerator guide](docs/design/accelerator.md) explains how to supply your own rules or model.

### Experimental Data

You can build Arbolearn, run the examples above, and run ordinary tests without downloading any experimental data. To inspect a published result, find its study ID in the [study index](crates/bench/measurements/index.md).

You can download research snapshots from [GitHub Releases](https://github.com/ciuzhienki/arbolearn/releases). Each snapshot includes historical test inputs (`tests.tar.gz`) and three collections of measurements (`search.tar.gz`, `learning.tar.gz`, and `execution.tar.gz`). The release's `index.json` maps study IDs to files, and `SHA256SUMS` covers the four packages and the index.

For example, use Python 3.11 or later from the repository root to download the historical test inputs and verify them offline.

```sh
python3 -EsB scripts/data fetch --package tests
python3 -EsB scripts/data verify --package tests
```

The tool derives the `data-` tag from the packages that the [catalog](data/catalog.json) describes. Source changes alone reuse the same verified downloads. The [measurement guide](crates/bench/measurements/README.md) explains how to fetch a single study with its dependencies and which historical reviews also need earlier source code.

### Learn More

- [Usage guide](docs/usage.md): detailed instructions for each feature
- [Learning guide](docs/design/learning.md): environments, training, and neural networks
- [Architecture](docs/architecture.md): how the parts fit together
- [Performance](docs/performance.md) reports the measurements and how to repeat them.
- [Glossary](docs/glossary.md): terms used in the documentation

## Maintenance

<!-- Maintenance status. By default, write: "This is a personal project maintained during spare time." -->

This is a personal project maintained during spare time.

<!-- region TEMPLATE MANAGED -->
## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and engineering details.
<!-- endregion -->
