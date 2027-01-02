# Build the Paired Tracking Worker

Run these commands at the repository root with Python 3.11 or newer, Git, a C linker, and the Rust toolchain from the [development setup](../../../../../../CONTRIBUTING.md#development-setup). The [builder](build.py) stages private copies of the device sources and applies [the candidate patch](mask.patch) only in that staging directory. It accepts the exact original or patched tree, reverses the patch when needed and checks both source digests before compiling. If the working tree has changed, pass `--source ROOT` pointing to the restored study snapshot. Use the study version of this directory and its adjacent [model](../waves/world.md) and [table layout](../segments/layout.rs).

**CPU check.** The default build calls `rustc` directly for the core, the two device libraries, and the worker. It requires no CUDA tools, driver, Cargo dependency downloads, or measurements. The command below checks five configurations in one process.

```sh
p=crates/bench/compare/compute/parallel/tracking
mkdir -p archives/lab
w=$(mktemp -d archives/lab/tracking.XXXXXXXX)
python3 -BS "$p/build.py" --work "$w/cpu"
cat > "$w/cells" <<'EOF'
a 4 32 1 817 T16 0
b 4 128 64 100 T4 18446744073709551615
c 32 32 16 817 F16 4
d 32 128 3 1974 P16 7
e 32 32 1 0 U16 1
EOF
"$w/cpu/worker" --check < "$w/cells"
```

Each input line gives `key width budget rows map_seed mode order_seed`. Use a unique key of 1 to 128 ASCII letters, digits, dots, underscores, or hyphens. Width selects Tag (4) or Stations (32). The budget is 32 or 128 and the batch contains 1 to 1,024 distinct starts. Seeds are unsigned decimal integers of 32 and 64 bits respectively. Starts follow the [same draw order](../waves/measure.rs) as the original study. Each build receives the same [adapter](../waves/adapter.rs), with only the library import changed.

| Mode | Precision | Root Cap | Interior |
| --- | --- | --- | --- |
| `T16` | `f64` | 16 | Tracking |
| `T4` | `f64` | 4 | Tracking |
| `F16` | `f32` via `Table::to_f32` | 16 | Tracking |
| `P16` | `f64` | 16 | PUCT with `c = 0.4`, `fpu = 0.2` |
| `U16` | `f64` | 16 | UCT with `c = 1` |

All modes use sequential halving and standardized values. The effective cap cannot exceed the support. The two caps coincide for Tag. The CPU check compares complete results from the two single-worker host searches and prints one line per input. The host can select its existing short-row implementation. A successful CPU check only certifies the host comparison. Device results may differ from CPU results.

```text
cpu key width budget rows map_seed mode order_seed players roots_hex actions_hex columns_hex
```

The three checksums use 64-bit `FNV-1a` with offset `cbf29ce484222325`, multiplier `100000001b3` and little-endian inputs. The first covers the ordered starting state IDs as `u32`. The second covers the chosen actions as `i64`. The third covers the concatenation of `action` (`i64`), `visits` (`u32`), `value`, `improved`, `policy_value` and `qvalues` (all four as `f64`). Fields follow [row order](../../../../../device/src/results.rs). The worker compares the bytes themselves before printing a digest. These short checksums help diagnose a mismatch.

**CUDA timing.** On Linux, cache the locked device dependencies and install the LLVM bundle and CUDA components described in the [offline builder](../waves/build.py). Set `XDG_DATA_HOME` to the bundle data root. Use `CUDARC_CUDA_VERSION=12080` to compile with cached libraries without a local toolkit. Running needs the driver, `libdevice`, and device zero. The optional build performs one offline Cargo dependency build per invocation, then compiles the two private libraries with matching flags. Share a separate Cargo target between these two commands to reuse the dependency build.

```sh
export CARGO_TARGET_DIR="$PWD/$w/target"
python3 -BS "$p/build.py" --cuda --work "$w/ab"
python3 -BS "$p/build.py" --cuda --control-pair --work "$w/aa"
"$w/ab/worker" < "$w/cells"
"$w/aa/worker" < "$w/cells"
```

The original crate `device_control` is imported as `arbolearn_device` and the second crate `arbolearn_device` as `device_variant`. Different crate names keep Rust types and kernel identities separate within the process. Names alone cannot guarantee equal timing. The control pair builds the original implementation under both names to measure residual differences. The worker uses independent prepared searches and the same device for both arms.

Reuse a trusted local build with `--paired-rsp "$w/ab/paired.rsp"`, or with `--control-pair --paired-rsp "$w/aa/identical.rsp"` for two originals. Keep the same CUDA option. The builder verifies the adjacent JSON record, including the argument digest and three library digests, before relinking. The response and compiler artifacts contain local paths. Keep them in the private work directory.

```text
cell key width budget rows map_seed mode order_seed players tree_bytes pack_a_ns pack_b_ns setup_a_ns setup_b_ns labels_a_ns labels_b_ns roots_hex actions_hex columns_hex
clock key group pass position arm ns
```

Each device cell records the byte count of one tree workspace, equal across arms. Packing includes the table conversion, roots, and configuration. Setup covers table upload and preparation. The first full result call can include compilation or deferred work. These fixed-order times are descriptive. The worker requires all columns to match bit for bit. It then records 68 fresh calls to `run_actions`, including the synchronous action read. Group zero warms both arms. Groups 1 to 16 each start in order `AB` if the corresponding bit of `order_seed` is zero and `BA` otherwise. Group zero uses the least significant bit. The second pass reverses the order. Pass and position start at zero. Checks against the full action vector and output formatting fall outside each interval. The worker reports a cell and all 68 clocks on success. Reject incomplete cells and any nonzero exit status.
