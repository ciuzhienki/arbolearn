# Frozen Othello Network

Every planner uses the same final parameters from the original packed fit with initialization 6801. This was the lower seed of two recovered 20-epoch records. The [earlier study](../../../../../../../docs/performance/training/decay.md#compare-on-new-positions) also ran separate fits with modified targets and policy decay. The checkpoint here comes from the initial record, before those refits. One frozen network can compare search decisions on new positions. It cannot measure variation across training runs.

## Verify the Inputs

Run these commands from the repository root with Python 3.11 or later. The six [small tests](test_source.py) need only the standard library and the repository. Set `input` to the directory containing the three archived inputs for the second command.

```sh
source_dir=crates/bench/compare/compute/parallel/endplay/training
python3 -B "$source_dir/test_source.py"
python3 -B "$source_dir/source.py" verify "$input"
```

| File | Contents | SHA-256 |
| --- | --- | --- |
| `final.f32` | 1,675,776 bytes | `31022ab96aa1c78e29d2399aadb94eacf2e191f18a82cddfbda119c224a6d98e` |
| `development.txt` | 256 roots in record order | `99dd1df1cf7f07131b0870ddf7dfebf7f0b2e7c91017afe311faaf5b7cb7751e` |
| `exclude.txt` | 9,814 observation pairs | `e6a9067efdfd01754385e5da07c95dcbcd2ad1181941b8d4e76a57eff0d1fc23` |

Given access to the original external record, set `record` to its path. [Extraction](source.py) checks its SHA-256 (`442b310d575cc8edc465c9c2bbb2a79625909fdba31ab27131bdb1ccba9313a4`, 30,954,029 bytes), the training configuration, the initial weights, both index schedules, the corpus, and the final payloads. Keep the record outside version control.

```sh
python3 -B "$source_dir/source.py" extract "$record" "$input"
```

The [export](../../../../../../burn/examples/othello/training/export.rs) uses `weights` for initialization, `first` for an independent one-step fit, and `final` for the last complete trial. Pack `final` as 418,944 little-endian binary32 values without a header. [ResidualNet](../../../../../../burn/src/_residual.rs) reads a bias-free stem of shape `[64,2,3,3]`, four convolution kernels of shape `[64,64,3,3]`, a policy matrix `[4096,65]`, and a value matrix `[4096,1]`. The last index varies fastest. Each of the two residual blocks computes `ReLU(x + 0.5 * conv2(ReLU(conv1(x))))`. Only the value head applies tanh.

The [encoding](../../../../../../burn/examples/othello.rs) interleaves the mover's and opponent's occupancy bits at each square in row-major order. Policy slots 0 through 63 are placements and 64 is a pass. Apply the legal mask before converting logits to weights. The scalar uses the mover's perspective. Negate it when White moves to obtain Black's value.

## Regenerate the Positions

The original [position generator](../../../../src/positions.rs) used seed `61590751 + 78367 * (6801 - 6800) = 61669118`. Keep the first 1,000 positions at 14 empty squares with at least two distinct legal win, draw, or loss outcomes. The [solver](../../../../src/othello/solver.rs) labels every legal move from the mover's perspective. This filter excludes positions where every move loses. The current generator reproduced all 1,000 histories and scores byte for byte. The SHA-256 of `endgames-14.json` is `fb43fb54f958e6a923afd34ca14147ecb2a29518aadfd3d098dfb677d3f00ba3`.

```sh
work=$(mktemp -d)
cargo build --release --locked --manifest-path crates/bench/compare/Cargo.toml
crates/bench/compare/target/release/arbolearn-compare positions "$work/cases" 1000 61669118
cases="$work/cases/endgames-14.json"
python3 -B "$source_dir/source.py" rebuild "$cases" "$work/rebuilt"
```

The first 744 roots supplied the policy targets and their 6,541 legal successors supplied the value pool. The last 256 roots were already evaluated during training experiments. Use them only for development. The development file contains one line per root, `own opp to_move passes`, in unsigned decimal with single spaces and a final LF. The two bitboards follow the mover. Black has player ID zero. A pass exchanges the bitboards and the player, and increments the pass count.

[Replay](../../../../python/panel_check.py) checks each recorded move. The exclusion file includes all 1,000 roots and all 8,814 direct children, including 2,273 children of development roots. For each observation, jointly transform the two bitboards by the eight square symmetries and retain the lexicographically smallest integer pair. The network cannot see absolute color or pass count. Store unique `own opp` pairs in ascending numeric order, using the same text format. This follows the [Rust split check](../../../../../../burn/examples/othello/diagnosis.rs).

For each new solved panel, call `position` on every row to check the history, legal action order, and label domain. The following check rejects symmetric root duplicates within a panel and rejects any root or child shared across panels. Distinct parents may share children within one panel. Verify the labels separately with the solver.

```python
from training.source import check_roots, load_exclude, position

excluded = load_exclude(input_dir / "exclude.txt")
for panel in panels:
    excluded.update(check_roots(map(position, panel), excluded))
```

## Refit on CUDA

The original [training schedule](../../../../../../burn/examples/othello/training.rs) made 465 Adam updates at rate 0.001 and epsilon 0.00001. Each update used 32 policy roots and 32 children. The policy shared mass equally between all optimal actions. Each child target used its parent's solved score with the sign reversed. The two streams shuffled independently. Each sample cycled through all eight board symmetries, advancing three views per appearance. The record contains 14,880 draws per stream.

To attempt a new fit, use the preceding `work` and `cases` variables. The packed CUDA path needs cuDNN 9 and NVRTC. Omit `cpu-fast` because [the trainer](../../../../../../burn/examples/othello/training/fit.rs) gives it priority and would reject the CUDA convolution setting.

```sh
cargo build --release --locked --manifest-path crates/burn/Cargo.toml \
  --no-default-features --features cuda-fast,resident --example othello
crates/burn/target/release/examples/othello --benchmark-packed "$cases" \
  256 64 2 20 children 7 winograd --d4-cycle --init-seed 6801 \
  --shuffle-seed 1070451 > "$work/refit.json"
python3 -B "$source_dir/source.py" extract --retrained "$work/refit.json" "$work/rebuilt"
```

The original [HW5](../../../../../measurements/hardware.md) record reports 758.577 ms of preparation, including packing and graph capture, 606.425 ms for the first fit, and 491.928 ms median across seven warm fits. Each trial starts with the same weights and fresh optimizer state. All eight fits, including result exports, took 4,050.515 ms in total. Preparation brings the measured subtotal to 4,809.091 ms. The separate one-step check, corpus generation, compilation, and final evaluation are outside that subtotal. Cost in currency was unrecorded. The present study reuses the checkpoint and charges prediction during search separately.

The historical source inventory had SHA-256 `c186f104141ca4b341d1e6811329572ed0e79fb2a69650cd584e73760542f367`. All 1,106 entries could be matched to archived sources. Its lockfile recorded Burn 0.22.1, CubeCL 0.11.4, and `cudarc` 0.19.10. The historical launcher reused an existing record when available. The record does not establish an exact Git revision, executable digest, or CUDA and cuDNN runtime versions. The local audit regenerated all initial weights and both draw schedules exactly. Repeated fits reported zero maximum weight spread on the original device. A new fit may still produce different bits. The `--retrained` check allows changes to the record bytes, including timings, while requiring identical solved positions, initial weights, index schedules, and final parameter bytes. A failed check disqualifies that fit from frozen-model comparisons.
