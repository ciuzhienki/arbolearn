# ReLU Gradients across Storage Layouts

[These seven tests](relu.rs) invoke `CubeBackend` directly. The control applies the [original ReLU patch](../relu.patch) to `burn-cubecl 0.22.1`. The candidate also applies the [row conversion fix](../rows.patch). Keep the original patch for the [recorded timing experiment](../README.md).

A tiled matrix and its row representation can have different physical axes. The control compared those axes before restoring the rows. When it chose the mask fallback, a row kernel received a tiled binding. Both paths now restore rows before the shape comparison. Plain inputs pass through unchanged.

The tests check both directions of a tiled and plain pair, two different tilings, same-rank broadcasting, and a float64 gradient with float32 activations. They also check tiled forward values and the selection of zero or the incoming gradient for signed zeros, infinities, and NaNs. The expected values come from host calculations in row order. All operands use one device and unquantized floating-point storage.

## Run the Isolated Check

Use Bash on Linux with an installed Rust toolchain, CUDA device 0, and the cached dependencies of the [Burn build](../../../../../burn/Cargo.lock). The LLVM build script can download its own bundle even in Cargo's offline mode. Check the installed bundle first. From the repository root, stage the [standalone manifest](probe.toml) and a private copy of the verified crates.io source.

```bash
set -euo pipefail
study="$PWD/crates/bench/compare/cubecl/activation"
llvm="${XDG_DATA_HOME:-$HOME/.local/share}/tracel/tracel-llvm-23.1.0-4"
test -f "$llvm/.tracel-llvm-installed"
work=$(mktemp -d)
cp "$study/tests/probe.toml" "$work/Cargo.toml"
cp "$study/tests/relu.rs" crates/burn/Cargo.lock "$work/"
crate=burn-cubecl-0.22.1
archives=("${CARGO_HOME:-$HOME/.cargo}"/registry/cache/index.crates.io-*/"$crate.crate")
archive=$(realpath "${archives[0]}")
checksum=8d00b95290d2a8de2529aea94c1106a96c7f433eb314da1bba133c068479e3ce
printf '%s  %s\n' "$checksum" "$archive" | sha256sum -c -
cd -P "$work"
tar -xzf "$archive"
patch -s -F0 -p1 -d "$crate" < "$study/relu.patch"
export CARGO_TARGET_DIR="$PWD/target" CARGO_NET_OFFLINE=true
cargo tree --offline --prefix none > versions
grep -Fx "burn-cubecl v0.22.1 ($PWD/$crate)" versions
grep -Fx 'cubecl v0.11.4' versions
grep -Fx 'llvm-sys v231.0.0' versions
```

Continue in the same shell. The first resolution updates the copied lockfile for this test package and the local backend. Keep it frozen for both runs. Verify that the control passes the forward and special-value cases while the layout tests expose the failure. A compiler error or a missing device cannot satisfy these checks.

```bash
check=(cargo test --frozen --release --test relu -- --test-threads=1)
if "${check[@]}" > before.log 2>&1; then
  cat before.log
  exit 1
fi
grep -Fm1 'storage-tiled' before.log
grep -Fx 'test tiled_forward ... ok' before.log
grep -Fx 'test signed_zeros_nan_and_nonfinite_gradients ... ok' before.log
grep -F 'test result: FAILED. 2 passed; 5 failed;' before.log
patch -s -F0 -p1 -d "$crate" < "$study/rows.patch"
"${check[@]}" 2>&1 | tee after.log
grep -F 'test result: ok. 7 passed; 0 failed;' after.log
```

The A16 integration run copied this test source unchanged into a temporary `mcts-burn` package. That package also carried the [activation dispatch change](../dispatch.patch) and CubeCL stream ordering patches. In the control, four cases hit the row guard. The plain output with a tiled gradient reached the broadcast code, which indexed beyond the mask's rank. All seven passed with the row conversion fix. The standalone check above patches only the backend. It tests activation semantics without running a learner or measuring performance.
