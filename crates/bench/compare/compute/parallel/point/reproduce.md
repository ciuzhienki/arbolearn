# Reproduce the Retained-Tree Comparisons

Use the root of a [copy made before the crate split](../../../../measurements/README.md#test-data). The scripts recognize the three exact source trees in [stage.py](stage.py), including the two successive patches. They work in new directories. Install the locked dependencies of the device crate before going offline. Use a physical core without competing work on its sibling for CPU timing, and one idle CUDA device for GPU timing. Record the compiler, clocks, driver, load and binary hashes separately on each host.

## Dual-Reader Run

Use an absolute scratch path outside the source tree. The following commands select x86. On Arm use `backend=arm`. On a CUDA host use `backend=gpu`, set `flags=(--features cuda)`, set `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` in the environment and configure the [device crate](../../../../../../docs/design/device.md). Adjust `core` for the host. Generate the four keys only once across backends. Preserve them with the records. Original keys are required for an archive replay. Omit `--fresh` on that path. A new key gives a new experiment.

```bash
set -euo pipefail
study=$PWD/crates/bench/compare/compute/parallel/point
root=$(mktemp -d)
core=4
backend=cpu
flags=()
mkdir "$root/$backend"
for phase in dev validation a b; do
  head -c 32 /dev/urandom >"$root/$phase.key"
done
python3 -BS "$study/jobs.py" "$root" --fresh
python3 -BS "$study/stage.py" "$root/ab"
python3 -BS "$study/stage.py" "$root/aa" --same
export CARGO_TARGET_DIR="$root/target-$backend"
for arm in ab aa; do
  cargo build --offline --locked --release --bin reader "${flags[@]}" \
    --manifest-path "$root/$arm/crates/device/Cargo.toml"
  cp "$CARGO_TARGET_DIR/release/reader" "$root/$backend/$arm"
done
for phase in dev validation a b; do
  order=(ab aa)
  if [[ $phase == b ]]; then order=(aa ab); fi
  for arm in "${order[@]}"; do
    taskset -c "$core" "$root/$backend/$arm" <"$root/$phase.in" \
      >"$root/$backend/$phase-$arm.tsv"
  done
  python3 -BS "$study/review.py" "$root" --phase "$phase" --backend "$backend" --fresh
done
python3 -BS "$study/support.py" "$root/support"
python3 -BS "$study/support.py" "$root/support-visits" --visits
```

Apply [the gates](protocol.md) between phases. With all three directories under `root`, run `review.py "$root" --fresh` and `cross.py "$root"` with `python3 -BS`. The second calculation forms exact products of integer durations. It also reports differences across backends.

### Separate Programs

Start in the same shell. [plain.py](plain.py) prepares Base and Direct. [visit_build.py](visit_build.py) prepares Lean and optionally the earlier probes with `--arms scan raw single lean`. To inspect the Arm screen, build all six programs. Use the same `--bin reader` build command as above on each source, copying the executables under the corresponding arm names in one folder. Run the following only after all builds finish.

```bash
trees=$root/trees
bins=$root/programs
python3 -BS "$study/plain.py" "$trees"
python3 -BS "$study/visit_build.py" "$trees" --arms scan raw single lean
mkdir "$bins"
for arm in base direct scan raw single lean; do
  cargo build --offline --locked --release --bin reader "${flags[@]}" \
    --manifest-path "$trees/$arm/crates/device/Cargo.toml"
  cp "$CARGO_TARGET_DIR/release/reader" "$bins/$arm"
done
if [[ $backend == arm ]]; then
  python3 -BS "$study/visit_screen.py" "$root/screen" "$root" \
    --builds "$bins" --cpu "$core" --fresh
  python3 -BS "$study/visit_screen.py" "$root/corrected" "$root" \
    --builds "$bins" --cpu "$core" --fresh --lean
fi
```

The collector now calls its seed digest `SEED_SHA256`. The [synthetic tests](test_review.py) restore the earlier name in memory and verify the repaired collector fingerprint recorded at launch.

Use a separate 32-byte key for [the Direct check](deployment.md). For each host call `deploy.py OUTPUT --key KEY --builds "$bins" --cpu "$core" --fresh` with `python3 -BS`. Add `--cuda` on GPU. For [confirmation](visits.md) retain the same Base. Rename the copy of Lean to `direct` in a new folder. The name denotes the second process. The executable hash identifies the actual implementation.

```bash
mkdir "$root/final" "$root/counts"
cp "$bins/base" "$root/final/base"
cp "$bins/lean" "$root/final/direct"
extra=()
case $backend in
  arm) folder=hw1/records ;;
  cpu) folder=x86 ;;
  gpu) folder=cuda; extra=(--cuda) ;;
esac
mkdir -p "$root/counts/$folder"
for panel in a b; do
  head -c 32 /dev/urandom >"$root/counts/$panel.key"
done
sha256sum "$root"/counts/*.key
for panel in a b; do
  key=$root/counts/$panel.key
  python3 -BS "$study/deploy.py" "$root/counts/$folder/$panel" \
    --builds "$root/final" --cpu "$core" --key "$key" --fresh "${extra[@]}"
done
python3 -BS "$study/visit_report.py" "$root/counts" --backend "$backend" --fresh
```

Use the same new confirmation keys across hosts. Generate them before seeing any output and replace the two key generation steps on subsequent hosts with copies. With all three hosts present omit `--backend`. The [timing report](results.md) retains the original x86 failure.

### Replay the Separate-Program Attachment

The SHA-256 of the initial dual-reader inventory is `eb45ea6cf1b2051412a2e4e1561eed22770db43f90c600cdd4c54150339fb053`. The separate-program raw inventory, `public-records.sha256`, covers 735 files (20,159,810 bytes) with inventory SHA-256 `ec4f33a9524ca9275ea4a7e17e6e15641afb3cdbca58199fbd3d0e181dc6a060`. [receipts.py](receipts.py) verifies it and recomputes process and order estimates without starting new searches. Give it the parent of `plain` and `counts`. This path checks the archived observations. Regenerating request seeds requires the original random inputs, which were inaccessible after a host restart. The original key-based reviews completed before that restart.

```sh
python3 -BS crates/bench/compare/compute/parallel/point/receipts.py \
  archives/lab/renew/point
```
