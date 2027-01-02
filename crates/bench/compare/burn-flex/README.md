# Preserve Boolean Masks in Burn Flex

In `burn-flex 0.22.1`, selecting rows from a boolean mask can return the right bytes with the wrong type. Flex uses one-byte storage for `Bool(Native)`, `Bool(U8)` and integer `U8`. Its indexing kernels use the storage element's type for the output. A later boolean operation can then encounter incompatible types. This surfaced when selecting legal-action masks for shuffled PPO batches.

The [select patch](select.patch) preserves the input type on the 2-D, single-element and contiguous-block paths. The [gather patch](gather.patch) applies on top of it and shares one private output constructor across both operations. The kernels still validate the source storage and copy the same elements. The patches leave integer, floating-point and quantization dispatch unchanged. They cover Flex's two supported boolean representations.

## CPU Results

On an x86-64 CPU, adding just the `select` test to the published package produced `U8` where the test expected `Bool(Native)`. After the first patch, both new tests and all 427 library tests passed. The tests exercise repeated indices, a slice with an offset, a transpose, a negative stride, and both general indexing paths. A separate integer control checks that 255 survives selection.

With only `select` fixed, the new `gather` test still returned `U8` for `Bool(Native)`. After the second patch, the four targeted tests and all 429 library tests passed on the same machine.

These are isolated dependency checks. The [Burn integration](../../../burn/Cargo.toml) continues to use the published dependency.

## Reproduce on a Private Copy

Run this from the project root with Git, Cargo and the published `burn-flex-0.22.1` source in Cargo's registry cache. The copy uses the crate's own lockfile, including its test dependencies. The shell checks the specific failing assertion before applying each fix. A failed build or a missing test stops the run.

```sh
(
    set -eu
    patches="$PWD/crates/bench/compare/burn-flex"
    src=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/src" -type d -name burn-flex-0.22.1 -print -quit)
    test -n "$src"
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    cp -R "$src" "$work/crate"
    cd "$work/crate"
    export CARGO_TARGET_DIR="$work/target" GIT_CEILING_DIRECTORIES="$work"

    check_flex_index() {
        change="$patches/$1.patch"
        git apply -p3 --check "$change"
        git apply -p3 --include=src/ops/bool.rs "$change"
        if cargo test --locked --lib "test_bool_${1}_preserves_dtype" >"$work/result" 2>&1
        then
            cat "$work/result"
            echo "Expected the original $1 kernel to lose the boolean type" >&2
            return 1
        fi
        cat "$work/result"
        grep -Fq 'left: U8' "$work/result"
        grep -Fq 'right: Bool(Native)' "$work/result"
        git apply -p3 --include=src/ops/gather_scatter.rs "$change"
        cargo test --locked --lib "${1}_preserves_dtype"
        cargo test --locked --lib
    }

    check_flex_index select
    check_flex_index gather
)
```
