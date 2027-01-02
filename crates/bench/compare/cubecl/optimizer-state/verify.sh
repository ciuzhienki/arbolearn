#!/usr/bin/env bash
# Run on a disposable CPU worker. Inputs are a published .crate and a new working directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ $# == 2 || ($# == 3 && ($3 == --prepare-only || $3 == --library-only)) ]] || {
  echo 'Usage: bash verify.sh burn-optim-0.22.1.crate NEW_DIR [--prepare-only|--library-only]' >&2
  exit 2
}
mkdir -- "$2"
cp -- "$1" "$2/upstream.crate"
cd -- "$2"
echo '3ae93fbc40f7cd0aab5deb1c94906a1bd40729ea6df9f3bcce586b1047a13b9c  upstream.crate' | sha256sum -c -
mkdir candidate
tar -xzf upstream.crate --strip-components=1 -C candidate
export CARGO_TARGET_DIR="$PWD/target" CARGO_HOME="$PWD/cargo" CARGO_INCREMENTAL=0
export CARGO_BUILD_JOBS=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd candidate
sha256sum -c "$here/before.sha256"
patch --batch --forward --fuzz=0 -p1 <"$here/parameter-state.patch"
sha256sum -c "$here/after.sha256"
if [[ ${3:-} == --library-only ]]; then exit 0; fi
patch --batch --forward --fuzz=0 -p1 <"$here/published-test-dep.patch"
patch --batch --forward --fuzz=0 -p1 <"$here/published-test-lock.patch"
echo '78da060a1c4943f4e5bd7050c2ed2bd5e0f5f0f5b4f629ba8d9f7f386df79787  Cargo.lock' | sha256sum -c -
cp -- "$here/public-state.rs" tests/public-state.rs
cat >>Cargo.toml <<'END_TEST'

[[test]]
name="public_state"
path="tests/public-state.rs"
END_TEST
if [[ ${3:-} == --prepare-only ]]; then exit 0; fi
rustc -V
cargo -V
cargo test --locked --features burn-core/flex --lib -- --test-threads=1
cargo test --locked --offline --features burn-core/flex --test lstm --test public_state -- --test-threads=1
cargo check --locked --lib --no-default-features --features std
cargo check --locked --lib --features tracing,burn-core/flex
cargo doc --locked --offline --lib --no-deps --features burn-core/flex
cargo test --locked --offline --lib --no-default-features --features std,burn-core/flex \
  parameter_state_ -- --test-threads=1

# Compare the same published source and test harness with and without the API.
function compare_bare_build() {
  local label=$1 status=0
  cargo check --locked --offline --no-default-features --lib >"../$label.log" 2>&1 || status=$?
  echo "$status" >"../$label.status"
  if [[ $status != 0 ]]; then
    grep -Eq "^error.*cannot find .*lr_scheduler.*crate root" "../$label.log"
    grep '^error' "../$label.log" >>"../$label.status"
  fi
}
compare_bare_build patched
patch --batch --fuzz=0 -R -p1 <"$here/parameter-state.patch"
sha256sum -c "$here/before.sha256"
touch src/lib.rs
compare_bare_build original
cmp ../patched.status ../original.status
cat ../patched.status
cargo test --locked --offline --features burn-core/flex --lib --test lstm -- --test-threads=1
patch --batch --forward --fuzz=0 -p1 <"$here/parameter-state.patch"
sha256sum -c "$here/after.sha256"
touch src/lib.rs
cargo test --locked --offline --features burn-core/flex --lib --test lstm --test public_state \
  -- --test-threads=1
