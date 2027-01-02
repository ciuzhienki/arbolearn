# CUDA Stream Dependencies in CubeCL 0.11.4

These [three tests](stream_order.rs) check whether the CUDA service orders a consumer after its producer. Each uses two streams and a scalar addition. They call CubeCL directly and observe when a binding would become usable. No test issues conflicting accesses.

## What the Tests Measure

Stream A creates a buffer containing 1. Stream B adds 5. The kernel uses the input as its output only when `Handle::can_mut` permits it.

- **Foreign write** (`shared=false`). B receives the only user handle. In the released runtime B can write in place. The returned handle still names A as its stream. When A resolves a read, it can miss the write on B.
- **Foreign read** (`shared=true`). A keeps a handle. B reads a clone and writes to a separate allocation. The service pins the input address while B reads it. The released runtime can still declare the input writable on A because converting the clone to a binding drops its handle count.

The third test changes the order. A creates separate buffers x and z. B resolves z and waits once. A then adds 5 to x **in place**. B resolves x for the first time. Its earlier wait covered the allocation of x but could not cover this later update. The test checks that the allocation really was reused and that B waited again.

Each test warms up its kernel. On the measured pass the CUDA service queues a 150 ms host callback on the kernel stream B in the first two tests and A in the third. The callback sets a flag just before returning. `Client::check` checks submission errors. The other stream then resolves its binding and synchronizes. Both streams finish before the test reads the result and checks that it is 6.

| Output | Meaning |
| --- | --- |
| `pending=true` | The marker had not fired at the start of the service probe. |
| `allowed=true` | A proposes a read, or A checked `can_mut` before cloning its handle and could write. |
| `owner_write=true in_place=true` | The third test is checking a new write to x on A. |
| `overtook=true` | The other stream finished synchronization before the kernel stream passed the marker. |

In the first two tests, `pending`, `allowed` and `overtook` all true indicate a missing dependency. The third requires `pending=true` and `overtook=false`. An expired marker at entry or two logical streams mapping to one CUDA stream makes the trial inconclusive. The tests fail in both cases. A pass alone cannot rule out a race. The callback duration says nothing about normal latency.

## Run the Probe

Use Bash on an idle Linux CUDA device with two physical streams. Disable launch blocking and profiling for this check. From the repository root, create a temporary project with the [standalone manifest](probe.toml). The first resolution uses the Burn lockfile to seed transitive versions. Check the runtime path printed for each trial.

```bash
set -eu
unset CUDA_LAUNCH_BLOCKING
files="$PWD/crates/bench/compare/cubecl/stream"
work=$(mktemp -d)
cp "$files/probe.toml" "$work/Cargo.toml"
cp "$files/stream_order.rs" crates/burn/Cargo.lock "$work/"
probe_stream_order() {
  local label=$1 result=0
  local options=(--manifest-path "$work/Cargo.toml")
  export CARGO_TARGET_DIR="$work/target-$label"
  for lib in runtime server cuda; do
    cargo tree "${options[@]}" --depth 0 -i "cubecl-$lib"
  done
  local test=(cargo test "${options[@]}" --release --locked --test stream_order)
  "${test[@]}" --no-run
  "${test[@]}" -- --ignored --test-threads=1 --nocapture > "$work/$label.log" 2>&1 || result=$?
  cat "$work/$label.log"
  grep -q '^test result:' "$work/$label.log"
  grep -q 'shared=false pending=true' "$work/$label.log"
  grep -q 'shared=true pending=true' "$work/$label.log"
  grep -q 'owner_write=true pending=true in_place=true' "$work/$label.log"
  grep -q 'running 3 tests' "$work/$label.log"
  if [[ $label == precise ]]; then return "$result"; fi
}
probe_stream_order stock
```

Continue in the same shell. The controls allow test failures. A build failure or a missing marker stops the sequence. Apply the [writer](writer.patch) and [reader](reader.patch) guards in order, then apply the [owner write change](owner.patch) to the server and CUDA backend. Each stage uses private source copies and an independent Cargo target directory.

```bash
src=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/src" -type d -name cubecl-runtime-0.11.4 -print -quit)
test -n "$src"
cp -R "$src" "$work/runtime"
cat >> "$work/Cargo.toml" <<'TOML'

[patch.crates-io]
cubecl-runtime = { path = "runtime" }
TOML
git -C "$work/runtime" apply "$files/writer.patch"
probe_stream_order writer
git -C "$work/runtime" apply "$files/reader.patch"
probe_stream_order both
for lib in server cuda; do
  src=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/src" -type d -name "cubecl-$lib-0.11.4" -print -quit)
  test -n "$src"
  cp -R "$src" "$work/$lib"
  printf 'cubecl-%s = { path = "%s" }\n' "$lib" "$lib" >> "$work/Cargo.toml"
done
patch -d "$work" -p1 -F0 < "$files/owner.patch"
probe_stream_order precise
cargo test --manifest-path "$work/runtime/Cargo.toml" --lib -- --test-threads=2
cargo test --manifest-path "$work/server/Cargo.toml" --lib -- --test-threads=2
```

## Owner Writes on the A16

On two release runs per build, the published stack passed 0/3 each time. The combined build passed 3/3 each time. All markers were pending at entry. The first two tests reproduced [HW5](../../../measurements/hardware.md) outcomes below. In the third test B finished early with the released versions and waited with all three changes. The combined build also included a Burn activation change. This probe issues no Burn operations. We did not measure an intermediate A16 build with just the two runtime guards.

The server normally uses a slice cursor to decide whether an earlier wait covers a binding. The experiment lets CUDA advance the cursor of the **written slice** after a successful submission. A backend without that tracking uses the owner stream's current cursor as a conservative bound. This can insert extra waits after unrelated commands.

The CPU probe counts cumulative waits when the reader resolves z, the owner reads x, the reader resolves z again, the owner updates x, and the reader checks z and then x twice. The five observations are from the reader side.

| Tracking | First `z` | After Owner Read | Unchanged `z` | Changed `x` | Repeat `x` |
|---|---:|---:|---:|---:|---:|
| Allocation only | 1 | 1 | 1 | 1 | 1 |
| Whole stream | 1 | 2 | 3 | 3 | 3 |
| Per slice | 1 | 1 | 1 | 2 | 2 |

The patched copy of `cubecl-server` passed 139 library tests on AArch64, including a host copy and a kernel submission. That offline build used plain test attributes in place of the logging helper and omitted optional Tracy support. This experiment leaves the application's pinned dependencies unchanged.

## Earlier HW5 Observations and Limits

On HW5 the marker was pending at entry in all six trials. Each cell shows the values of `allowed` and `overtook`, in that order.

| Runtime | Foreign Write | Foreign Read | Passed |
| --- | --- | --- | ---: |
| Released | true, true | true, true | 0/2 |
| Writer patch | true, false | true, true | 1/2 |
| Both patches | true, false | false, true | 2/2 |

The writer guard prevents B from writing in place on A's allocation. B allocates its own result, so A can see the correct producer. The reader change keeps a handle alive in a foreign binding. The existing queue in `cubecl-server/src/stream/event.rs` pins a copy through the consumer's completion event. In the last trial A **still finished first**, but it could no longer overwrite the input.

These observations come from the probe running as an integration test in release builds of the Burn adapter. The two modified builds also included an experimental ReLU implementation. The probe calls CubeCL directly. Two separate checks using Burn tensors passed with both patches. The patched runtime also passed 144 library tests on a Linux x86-64 CPU, including the three new checks for stream identity, ordinary reuse, and the lifetime of a shared reader.

Both guards consult `StreamId::current()` on the thread checking or creating the binding. They assume that it names the submission stream. Moving an existing binding to a different stream, overriding the client with unsafe `set_stream`, or bypassing `can_mut` can invalidate this assumption. The guards can delay reuse or force another allocation. This experiment tests ordering in eager execution. Unsafe graph replay still requires the caller to keep buffers alive, exclude concurrent access, and refresh inputs and read outputs on the capture stream.
