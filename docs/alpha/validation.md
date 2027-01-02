# Verifying the Alpha

The [acceptance results](acceptance.md) record the configurations, example outcomes, and limits of the checks on this preview.

## Check a Working Tree

Run `scripts/test/parallel` on a CPU with Rust and Python 3.11 or later. It checks recursive policies, particle weights, trajectories, and action choices without a training run, a device driver, or archived observations. Add `--archive` to check two [readouts of stored policies](../../crates/bench/compare/compute/parallel/readout/README.md) against the measured sources. Missing inputs fail this check. Use [the catalog](../../crates/bench/measurements/README.md#choose-a-check) to review other panels or reproduce a collection.

From the repository root, use one Cargo process at a time if memory is limited. A release test run can spend several minutes compiling the test binary before it emits any test names.

```sh
scripts/check/learning --low-memory runtime
scripts/check/learning --low-memory examples
scripts/check/learning --low-memory native
scripts/check/learning --low-memory cpu
scripts/check/learning --low-memory fast
scripts/test/archive
```

The [learning checks](../../scripts/check/learning) exercise feature combinations and separate workspaces. The `runtime` check inspects normal and build dependencies, including those of optional CUDA configurations. It does not run CUDA. The `examples` check runs the nine CPU examples. The `native` check includes the main workspace and tuning. The two CPU backend checks include the neural learner and optional faster kernels. The accelerator checks need a compatible NVIDIA device. Use independent workers and an idle device for [performance comparisons](evidence.md).

Check available space before unpacking a large study. [Disk use](../../crates/bench/measurements/README.md#disk-use) explains the optional limit on free space and how to measure shared blocks.

The ordinary [archive tests](../../scripts/test/archive) run on synthetic observations and compact regression cases. Use `mise run test:archive` and `mise run test:study` with a checkout that has no experimental data. The [measurement guide](../../crates/bench/measurements/README.md) lists the independent import, review, and collection commands. Review requires the selected datasets even when the ordinary tests pass.

With the [required groups](../../crates/bench/measurements/README.md) in the cache, run [scripts/test/studies](../../scripts/test/studies) alone to verify the [target copies](../../crates/bench/compare/training/quality/refresh/README.md), [sustained periods](../../crates/bench/compare/training/quality/refresh/periods/README.md), [additional task panels](../performance/generalization/replication/README.md), [allocation](../performance/generalization/replication/allocation/README.md), and [equal-cost search](../performance/generalization/transfer-budget/README.md) on deterministic and slippery terrain. This subset uses Bash, Python 3.11 or later with its standard library, `sha256sum`, and `diff`. It checks the input digests and rebuilds the tables for the [decision experiments](decisions.md), including paired target schedules, CPU timing, calibration, and the [risk and transfer tests](generalization.md#risk-over-a-whole-skill).

After importing the complete collection, run `scripts/test/archive --full` or `mise run review:archive`. The checkout audit needs the historical Git objects listed in [the patch inventory](../../crates/bench/compare/patches.tsv). It checks the patches, then starts the same [offline review](../../scripts/test/review) as the extracted study package. The older `--planner` option runs this full check too. The review includes the [CPU supervision panel](../../crates/bench/compare/training/supervised/alpha/README.md), the [Rust planner](../../crates/bench/compare/training/quality/repeat/README.md#reproduce), and the [forward verifier](../performance/generalization/transfer-budget/slippery/adaptive/shift/forward.rs). No retraining, JAX environment or accelerator is required.

### CPU Reference Memory

For the optional [supervised comparison](../../crates/bench/compare/training/supervised/alpha/README.md), use a separate Python environment for CPU measurements. Selecting the CPU backend can still load installed CUDA extensions. Their memory counts toward the peak for the entire JAX process.

```sh
work=$(mktemp -d)
uv venv --python 3.12 "$work/cpu"
py="$work/cpu/bin/python"
uv pip install --python "$py" -r crates/bench/compare/python/requirements/cpu.txt
JAX_PLATFORMS=cpu "$py" -I -c 'import jax, sys
print(jax.__version__, jax.default_backend(), "jax_cuda12_plugin" in sys.modules)'
```

The [Othello runner](../../scripts/bench/compare) keeps its Python environments in `crates/bench/compare/target/python/cpu` and `crates/bench/compare/target/python/cuda`. It leaves any existing `crates/bench/compare/.venv` alone. For manual comparisons, use a clean environment like the one above.

With the current [CPU dependencies](../../crates/bench/compare/python/requirements/cpu.txt), expect `0.12.1 cpu False`. Use `"$py"` for the comparison runner. Remove the temporary environment after checking the results. The Rust examples need none of these Python packages.

## Check a GPU

Use a compatible CUDA driver, NVRTC, and cuBLAS for the GPU checks. The residual network path also needs cuDNN 9. Check that the library loader sees the intended version. Finding the CUDA driver and cuBLAS alone does not establish that cuDNN is available. The two explicit GPU checks enable `ARBOLEARN_TEST_CUDA=1` so gated device tests run.

```sh
scripts/check/learning cuda
scripts/check/learning cudnn
```

The second command exercises experimental features, including state carried across CUDA graphs and vendor matrix products. It also runs the [replay recovery test](../../crates/burn/tests/resume.rs). Run `scripts/check/learning pair` only on a machine with two compatible devices.

For the [CUDA return scan](../../crates/bench/compare/compute/parallel/propagation/README.md), test the actual kernels and host fallback with the same locked dependencies. Check the signed zeros, low words, error rows, and reuse after a failed download. Running the archived comparison below only rebuilds the tables.

```sh
ARBOLEARN_TEST_CUDA=1 cargo test --offline --locked --release --manifest-path crates/device/Cargo.toml --features cuda --lib --test returns --test edges --test root_traces --test trace --test vtrace --test advantages --test gathered -- --test-threads=1
```

## Check the Saved Studies Offline

First [import the attachments](../../crates/bench/measurements/README.md#import-and-use-records-offline) for the [decision results](decisions.md) and [compute studies](compute.md), including the [follow-up comparisons](adaptation.md). Use the study package for a portable review. It includes the Rust preview, reviewers, source inventories, summaries, and raw measurements. Use Bash, Python 3.11 or newer, GNU `sha256sum`, `xargs`, `patch`, `diff`, Git, and a Rust toolchain suitable for the included workspaces. The first command checks the layout in a temporary archive and discards it. Use a fresh directory for the second.

The builder stages a source copy under `archives/lab/`. It reads each cached attachment in turn and streams verified members into the archive. Reserve space for one compressed package on the output volume. In a checkout, `--studies --check` uses `archives/lab/` unless you set `TMPDIR`. Extracting a package for review still needs room for its expanded contents. If space is tight, [review one study](../../crates/bench/measurements/README.md#collect-from-source) directly from its cached group.

Both commands check the quick start and Cargo entry points inside the archive they build. Test the extracted sources separately to catch missing inputs used during compilation. Use `python3 -BS` inside an extracted study package to avoid writing bytecode into its verified tree. A new package built there goes to a sibling `dist/` directory by default.

```sh
python3 -BS scripts/package-alpha.py --studies --check
python3 -BS scripts/package-alpha.py --studies dist/review
(cd dist/review && sha256sum -c arbolearn-studies.tar.gz.sha256)
copy=$(mktemp -d)
tar -xzf dist/review/arbolearn-studies.tar.gz -C "$copy"
(
  set -e
  cd "$copy/arbolearn-studies"
  sha256sum --quiet -c FILES.sha256
  python3 -EsB scripts/data verify --files . --package search --package learning --package execution
  ARBOLEARN_REVIEW_JOBS=4 scripts/test/review --full
)
```

For a local package that you trust, the following command checks the adjacent digest, extracts the files into a temporary directory, verifies the contents, runs the packaged reviewer, and removes that directory on success or failure.

```sh
ARBOLEARN_REVIEW_JOBS=2 python3 -BS scripts/measurements.py review-package dist/review/arbolearn-studies.tar.gz
```

Use `--verify-only` to check the contents without running the packaged reviewer. A matching checksum alone cannot establish who supplied the code.

For manual review, use a separate extraction directory outside any checkout's source folders. The review verifies every requested dataset, checks the digest list, and rejects unlisted package files. It permits local Cargo build output in a package's `target/` directory. Use `ARBOLEARN_REVIEW_JOBS=1` to process one study at a time. The [value check](../../scripts/test/values) builds the core and environment libraries offline. It reconstructs policies from raw predictions and uses the Rust tasks to check the Python tables for the two single-network studies. It checks decisions after training. It cannot reconstruct hidden weights. The [compute check](../../scripts/test/compute) covers subsequent comparisons. See the [list of studies and their required data](../../crates/bench/measurements/README.md#collect-from-source) to check one experiment at a time. The checkout runs the extra historical patch checks.

Keep the extracted sources and records together until the review finishes. Some Rust examples locate panels using the path saved when Cargo compiled the crate. The reviewer creates a fresh build directory under `CARGO_TARGET_DIR` or the study tree's `target/` to keep that path local to this run. The [regression test](../../scripts/measurement/test_policy.py) checks cleanup after success and failure.

A successful review can reproduce a failed experiment. The [variable batch reader](../../crates/bench/compare/compute/system/window/README.md) checks the partial records left by an Arm numerical mismatch. That result rules out a timing claim. The [separate rerun](../../crates/bench/compare/compute/system/guarded/README.md) used new seeds and a fallback. It never exercised the one-row path in the measured runs. Check the [targeted cases](../../crates/bench/compare/compute/system/single/README.md) before relying on exact recovery.

Use the supplied commands for Python 3.11. A few frozen readers depend on the summation of floating point scores. The [compatibility wrapper](../../scripts/measurement/rounded.py) applies compensated summation within those readers on 3.11 so calibration and rounded tables can be checked exactly. It leaves the original files intact.

### Review Fixed Teachers and Planning Operators

The [parallel reference guide](../../crates/bench/compare/compute/parallel/README.md) lists the small CPU checks. Ordinary tests reconstruct the recorded teacher variants without running training or loading raw data. With the groups in the local cache, use the following commands from the repository root.

```sh
scripts/test/compute labels
scripts/test/compute runs
scripts/test/compute boards
scripts/test/compute gradients
scripts/test/compute conditioning
scripts/test/compute endpoints
scripts/test/compute centering
scripts/test/compute projection
scripts/test/compute discoveries
scripts/test/compute spread
scripts/test/compute propagation
scripts/test/compute bitwise
```

The first two check the original collection modes and the two CPU architectures. The third checks one fixed network's archived predictions, the action comparison, and two proofs of a label error bound. The [four-draw review](../../crates/bench/compare/compute/parallel/gradients/reproduce.md) replays the two blind panels, the bounded backup, the shared student's exported fits, and device measurements. The [discovery review](../../crates/bench/compare/compute/parallel/conditioning/reproduce.md) verifies separate games and the cost and error of single-step payoff estimates. These reviews run without the Go model or a GPU. The last compares complete serial and corrected device outputs. These commands review observations. Use the individual protocol for a fresh collection. The [next backend comparison](jax-checklist.md) is a plan.

The [posterior example](../../examples/posterior/main.rs) has separate checks for [bounded storage](../../crates/bench/compare/compute/parallel/endpoints/reproduce.md), the [label bound](../../crates/bench/compare/compute/parallel/centering/reproduce.md), and [policy gain](../../crates/bench/compare/compute/parallel/projection/reproduce.md). The [library check](../../crates/bench/compare/compute/parallel/discoveries/reproduce.md) includes both CPU architectures and a single-batch scoring service. The [CUDA schedule check](../../crates/bench/compare/compute/parallel/spread/reproduce.md) verifies 33 files on a CPU and can separately rebuild both GPU executables. Only fresh device collection compares every output word in memory. Run `scripts/test/measurements` to stage the two source trees without a GPU or the records.

## Assemble a Local Source Package

Run the [packaging script](../../scripts/package-alpha.py) with Python 3.11 or later. It copies the working files, so check the intended changes first. The optional `--check` mode asks Cargo for every workspace target offline and verifies that a temporary archive includes its manifest and entry point. The packager streams both the inputs and the output. It leaves the output directory untouched. Run the extracted tests as well to catch missing modules or data files. A new directory keeps the previous package intact.

```sh
python3 -BS scripts/package-alpha.py --check
python3 -BS scripts/package-alpha.py dist/preview
preview="$PWD/dist/preview"
(cd "$preview" && sha256sum -c arbolearn-alpha.tar.gz.sha256)
work=$(mktemp -d)
tar -xzf "$preview/arbolearn-alpha.tar.gz" -C "$work"
cd "$work/arbolearn-alpha"
```

The package includes the Rust workspaces, examples, kernel sources, one optional environment adapter, and a [short README](start.md). It preserves every included manifest and lockfile. The preview name identifies this snapshot independently of its Cargo version. Packaging does not make a commit, create a tag, or upload anything. The full study archive is a separate package. Python bindings and JAX controls remain in the checkout.

## Verify an Extracted Copy

Continue in the same shell from the extracted directory. Use Rust 1.95 or newer for this loop, which includes Burn. These commands build and test the CPU example targets with default features, then run the delivery example. To run the nine CPU examples from the checkout use `scripts/check/learning --low-memory examples`. Start with a populated registry cache. If the cache is empty, first run `cargo fetch --locked --manifest-path <manifest>` online for each of `Cargo.toml`, `crates/device/Cargo.toml`, and `crates/burn/Cargo.toml`. Choose a location with several GB of free disk space for the build directory. Each workspace uses a separate empty target. Cargo will fail if a dependency is missing.

```sh
(
  set -eu
  build=$(mktemp -d "$preview/build.XXXXXXXX")
  printf 'Build directory %s\n' "$build"
  export CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0
  export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
  for crate in . crates/device crates/burn
  do
    export CARGO_TARGET_DIR="$build/$crate/target"
    cargo test --offline --locked --manifest-path "$crate/Cargo.toml" --workspace --all-targets -- --test-threads=1
    cargo test --offline --locked --manifest-path "$crate/Cargo.toml" --workspace --doc
  done
  CARGO_TARGET_DIR="$build/target" cargo run --offline --locked --example delivery
)
```

Remove the temporary build and extraction directories after inspecting the results. The README includes a separate consumer example and instructions for copying the Double DQN recovery test. Test that configuration separately. Development dependencies can enable features that a consumer has disabled. To exercise only supervised learning, omit the neural crate and select just `learning`.

The [generalization panel](generalization.md) documents a separate release run of 14 tasks. The ordinary tests replay the worst observed regression on each affected task. For all 3,136 pairs, use `scripts/test/regressions` in the extracted study package or the checkout with cached data. The ordinary source package can generate a new panel with `cargo run --release --offline --locked --example generalization -- --held-out --exact --csv`.
