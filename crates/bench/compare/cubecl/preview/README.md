# Compare Burn Releases in Isolation

Use the same sources, feature flags, and execution contract on both sides. The following Bash commands use a private copy of the preview manifest so that changing dependencies there leaves both lockfiles in the repository intact. Keep the generated preview lock with the results. Set `backend=cpu-fast,search,mlp-plan` and omit `--cuda` for CPU measurements.

```sh
set -eu
backend=profile-graph,search,cube-adam,cube-root,mlp-plan
target=$(mktemp -d)
export CARGO_TARGET_DIR="$target"
cargo build --manifest-path crates/burn/Cargo.toml --locked --release \
    --no-default-features --features "$backend" --example q_control --example products
cp "$target/release/examples/q_control" "$target/stable"
cp "$target/release/examples/products" "$target/products-stable"
trial=$(mktemp -d "$PWD/.burn-probe.XXXXXXXX")
cp -R crates/burn/src crates/burn/examples crates/burn/tests crates/burn/bench crates/burn/Cargo.toml "$trial/"
sed -i 's/"0.22.1"/"=0.23.0-pre.4"/g' "$trial/Cargo.toml"
sed -i 's/"=0.11.4"/"=0.12.0-pre.4"/g;s/"=231.0.0"/"=231.0.1"/;s/, "mcts-device?\/cuda"//;s/, "dep:mcts-device"//;/^mcts-device = .*optional/d' "$trial/Cargo.toml"
sed -i 's/\.shared()/\.into_shared()/g' "$trial/src/_checkpoint.rs"
sed -i '/let allocator = self.device.memory_pool_usage()/,/^                });/c\                let allocator = serde_json::Value::Null;' "$trial/bench/q_control.rs"

patch -d "$trial" -p1 < crates/bench/compare/cubecl/preview/preview-capture.patch
b="$trial/Cargo.toml"
cargo generate-lockfile --manifest-path "$b"
cargo build --manifest-path "$b" --locked --release \
    --no-default-features --features "$backend" --example q_control --example products
cp "$target/release/examples/q_control" "$target/preview"
cp "$target/release/examples/products" "$target/products-preview"
python3 crates/bench/compare/training/control.py "$target/preview" \
    --reference "$target/stable" --task lake cliff inventory --cuda --workers 2 \
    --steps 12 --check-trace --json "$target/releases.json"
```

Both releases must compile the same set of accelerated operations. The preview needs the renamed checkpoint conversion and LLVM bindings compatible with its version of `pliron`. The [graph adapter](preview-capture.patch) also follows its [planning protocol](https://github.com/tracel-ai/burn/blob/v0.23.0-pre.4/crates/burn-tensor/src/tensor/api/graph.rs). Each planning run ends with the outputs alive. Merely compiling against the new version leaves graph creation failing when the recording opens. The example disables the old pool counter on the preview side. Do not interpret that missing measurement as zero. The `resident` extension interchanges raw buffers with a device stream and is deliberately outside this experiment. The preview changed the stream and binding APIs. Porting those calls requires a separate lifetime and ordering review. The application continues to use the published 0.22.1 release.

## Test the Single-CPU Queue Change in the Burn Preview

Continue the CUDA preview build above in the same Bash shell. Both binaries in this comparison use Burn `0.23.0-pre.4`, CubeCL `0.12.0-pre.4` and the same graph adapter. Only the second binary uses [the two spin changes](../device-single-cpu.patch). Use Python 3.11 or later for the lockfile check. The comparison stops if any dependency changes beyond replacing the registry source for `cubecl-common` with the local copy.

```sh
test "$backend" = profile-graph,search,cube-adam,cube-root,mlp-plan
test ! -e "$trial/common"
src=$(find "${CARGO_HOME:-$HOME/.cargo}/registry/src" -type d -name cubecl-common-0.12.0-pre.4 -print -quit)
test -n "$src"
cp -R "$src" "$trial/common"
patch -d "$trial/common" -p3 < crates/bench/compare/cubecl/device-single-cpu.patch
cp "$trial/Cargo.lock" "$target/preview.lock"
printf '\n[patch.crates-io]\ncubecl-common = { path = "common" }\n' >> "$b"
cargo tree --manifest-path "$b" --offline --no-default-features --features "$backend" --depth 0
python3 - "$target/preview.lock" "$trial/Cargo.lock" <<'PY'
import sys
import tomllib

def packages(path):
    with open(path, "rb") as f:
        return tomllib.load(f)["package"]

stock, patched = map(packages, sys.argv[1:])
for name, version in (("burn", "0.23.0-pre.4"), ("cubecl", "0.12.0-pre.4"),
                      ("cubecl-common", "0.12.0-pre.4"), ("llvm-sys", "231.0.1")):
    if [p["version"] for p in stock if p["name"] == name] != [version]:
        raise SystemExit(f"expected only {name} {version}")
common, = (p for p in stock if p["name"] == "cubecl-common")
if not common.pop("source", "").startswith("registry+") or not common.pop("checksum", None):
    raise SystemExit("expected the registry crate in the preview control")
if stock != patched:
    raise SystemExit("unexpected dependency change or unused queue patch")
PY
cargo build --manifest-path "$b" --locked --offline --release \
    --no-default-features --features "$backend" --example q_control --example products
cp "$target/release/examples/q_control" "$target/skip"
```

The [HW5](../../../measurements/hardware.md) runs used one pair of workers per case, with alternating blocks. The first two comparisons exercise normal submission with one and two logical CPUs. The last uses a recorded fit and prediction graph on one CPU. Keep the CPU mask, clock readings, binary hashes, and replay hashes with each result. These blocks share worker state. Use fresh pairs for an independent timing gate.

```sh
queue_pair() {
    local tag=$1
    shift
    python3 crates/bench/compare/training/control.py "$target/skip" --reference "$target/preview" \
        --cuda --seed 41 --batch 17 --hidden 31 --steps 12 --sync 8 --warmup 2 \
        --method double returns --diagnostics --check-trace --json "$target/$tag.json" "$@"
}
for workers in 1 2
do
    queue_pair "skip-cuda-$workers" --workers "$workers" --engine burn --inference resident \
        --task lake cliff inventory --repeat 6 --blocks 7 --warmup-ms 140
done
queue_pair skip-graph --workers 1 --engine graph --inference graph \
    --task lake inventory --repeat 41 --blocks 10 --warmup-ms 700
```

Collect diagnostics separately on lake with Double DQN. The node trace requires Nsight Systems. The host samples require Linux and `gperftools`. The one-CPU control used a shorter sample window because the queue stalled. Compare fractions of samples in submission routines, keeping the sample counts with the profiles.

```sh
for workers in 1 2
do
    python3 crates/bench/compare/training/control_profile.py --program "$target/skip" \
        --workers "$workers" --steps 12 --warmup 3 --repeat 3 --sample-clocks \
        --output "$target/skip-$workers" > "$target/skip-$workers.json"
    for binary in preview skip
    do
        n=75
        if test "$binary" = preview && test "$workers" = 1
        then
            n=20
        fi
        out="$target/cpu-$binary-$workers"
        python3 crates/bench/compare/training/control_profile.py --program "$target/$binary" \
            --workers "$workers" --steps 12 --warmup 2 --repeat "$n" --cpu-samples \
            --frequency 750 --output "$out" > "$out.json"
        google-pprof --text "$target/$binary" "$out.prof" > "$out.txt"
    done
done
```

The [profile reader](../../training/control_profile_trace.py) reports host CUDA calls under `api_groups` and CUPTI wait intervals under `synchronization`. Both can overlap GPU work. The node report counts graph executions of each activity kind in `graph_nodes.*.calls` and distinct exported identifiers in `distinct_ids`. Missing identifiers or wait tables leave the corresponding measurement unavailable. A `--whole-graph` capture reports graph intervals only. Use a separate node capture to check dispatch.

Run `python3 crates/bench/compare/cubecl/timeline.py --sqlite run.sqlite > timeline.json` to retain [symbol and gap totals](../timeline.py) in nanoseconds. The `gpu` union includes copies and fills. The `kernels` union excludes them. A gap within one stream can join nodes of one graph launch or separate submissions. Ambiguous gaps go to `other`. One JAX fit can issue many launches. Symbol families describe visible operations, and gaps alone cannot establish host overhead. Whole graph exports provide interval totals only.
