# A Leaf Loses Its Backward Step after Two Merges

On a single Arm CPU, Burn 0.22.1 with Flex reported that a gradient tape had already been consumed **on the first backward call**. The [public probe](../../../crates/bench/compare/burn/merged_leaf.rs) uses three scalar inputs and two operations. It needs neither a training loop nor a GPU.

## Follow the Leaf

Create tracked inputs `a = 2`, `b = 3`, and `c = 5` in that order. Compute `x = b + c` and `y = a * x`. Burn chooses the graph with the lowest origin identifier when operations join several graphs.

1. Forming `x` moves the step for `c` into the graph of `b`. The locator redirects `c` to that graph, but records only `x` as an alias.
2. Forming `y` moves the merged steps to the graph of `a`. The locator redirects `b` and `x`. It misses `c`, which still points to the empty server.
3. Calling `c.backward()` looks up the empty server and fails. It should give a unit gradient. A separate backward pass on `y` can reuse parameter leaves and must return gradients `8`, `2`, and `2`.

The first correction tracked moved origins and kept consumed ones out of the locator. Two further cases still failed. After forming `x`, consume `b` directly. Rejecting another backward on `b` or tracking its original input again could replace the alias set before the next merge.

The [candidate](../../../crates/bench/compare/burn/autodiff-alias.patch) also makes backward lookup read-only and finds a surviving graph through a live alias when an input needs registration again. The [locator tests](../../../crates/bench/compare/burn/autodiff-alias-tests.patch) check both routing and cleanup. After the last key goes away, a weak reference must no longer resolve.

On AArch64, both original locator checks and the first public example failed before the fix. With the first correction the three checks passed, but the two additional public cases failed. The full candidate passed those five checks and built without default features. On x86-64, all three locator checks and all three public cases failed against the original source and passed after applying the full candidate. This includes releasing the last reference after registration.

## Replay in a Temporary Directory

Use a Rust toolchain compatible with Burn 0.22.1. Start at this repository's root with `src` set to a pristine `burn-autodiff-0.22.1` source directory. Choose a temporary directory outside any Git work tree. The two packages start with the project's lockfile. Cargo can update the temporary copies for the local dependency.

```sh
files="$PWD/crates/bench/compare/burn"
work=$(mktemp -d)
cp -R "$src" "$work/autodiff"
mkdir "$work/probe"
cp "$files/merged_leaf.rs" "$work/probe/"
cp crates/burn/Cargo.lock "$work/probe/"
cp crates/burn/Cargo.lock "$work/autodiff/"
cd "$work/autodiff"
export CARGO_TARGET_DIR="$work/target" CARGO_PROFILE_TEST_DEBUG=0
cat > ../probe/Cargo.toml <<'TOML'
[package]
name = "aliases"
version = "0.1.0"
edition = "2024"

[[test]]
name = "merged_leaf"
path = "merged_leaf.rs"

[dependencies]
burn = { version = "=0.22.1", default-features = false, features = ["std", "autodiff", "flex"] }

[patch.crates-io]
burn-autodiff = { path = "../autodiff" }
TOML
git apply --check "$files/autodiff-alias-tests.patch" "$files/autodiff-alias.patch"
git apply "$files/autodiff-alias-tests.patch"
cargo tree --manifest-path ../probe/Cargo.toml -i burn-autodiff --depth 0
cargo test --lib runtime::graph::nested_merge
cargo test --manifest-path ../probe/Cargo.toml --test merged_leaf -- --test-threads=1
```

Check that Cargo lists the temporary copy of `burn-autodiff`. Expect test failures with the original implementation. Inspect both test commands separately. A compiler error cannot reproduce the incorrect graph identity or the erroneous consumed-tape panic. Apply the candidate in the same directory and run both suites again.

```sh
git apply "$files/autodiff-alias.patch"
cargo check --no-default-features
cargo test --lib runtime::graph::nested_merge
cargo test --manifest-path ../probe/Cargo.toml --test merged_leaf -- --test-threads=1
```

These tests cover sequential registration, rejection, merging, and release. They do not exercise concurrent registration during backward or [roots abandoned without any backward pass](updates/roots.md). The project and its training benchmarks still use the published dependency.
