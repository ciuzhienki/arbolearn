# Host Memory During Repeated Updates

On [HW5](../../../../crates/bench/measurements/hardware.md), 16,384 recorded policy and value updates grew host memory by 76.56 MiB for an MLP and 95.61 MiB for a residual network. The CUDA pool stayed the same size. The next ordinary backward pass took 130 and 191 ms. Both effects disappeared when Burn reclaimed discarded roots during the run.

## Isolate the Cause

Burn 0.22.1 registers trainable tensors in its host graph registry. The [recorded update](../../../../crates/burn/src/_capture/gradient.rs) runs the captured forward and backward kernels on CUDA. Adam still creates new trainable tensors on the host. The replay bypasses the host backward pass that normally collects unused graphs. Switching back to ordinary training then pays for the accumulated work.

The [probe](../../../../crates/burn/bench/graph/lifetime.rs) runs each network and mode in a fresh process. It cycles through seven batches of seven examples. First it runs 16 ordinary updates to warm up the kernels and 16 in the selected mode. It samples memory before timing and after 1,024, 4,096 and 16,384 more updates. The recording stays alive during the first ordinary update and the 16 that follow.

| Build | Model | RSS Growth (KiB) | Last 12,288 (KiB) | First Ordinary Update |
| --- | --- | ---: | ---: | ---: |
| Original replay | MLP | 78,400 | 58,848 | 129.933 |
| Original replay | Residual | 97,908 | 73,696 | 191.274 |
| Burn patch | MLP | 96 | 36 | 1.523 |
| Burn patch | Residual | 92 | 44 | 2.030 |
| Periodic collection | MLP | 496 | 108 | 1.472 |
| Periodic collection | Residual | 456 | 96 | 2.111 |

The last column uses milliseconds. The [samples](../../../../crates/bench/measurements/index.md#burn-cuda-updates) also include six ordinary runs. Each grew by 48 or 52 KiB. The recorded variants all ended at the same losses, with 16 MiB reserved on the device. The probe checks the next update against a restored learner, inspects every Adam counter and verifies the gradients on a fresh batch. Each series has one process. Use these timings to locate the pause. They cannot establish a steady throughput ranking.

The interventions act at different points.

* The experimental [Burn patch](../../../../crates/bench/compare/cubecl/autodiff/autodiff-roots.patch) reclaims unshared, unused roots on registration. It amortizes scans over newly created graphs and drops retired state after releasing the registry lock. It ran on the original replay path. The build here has no dependency patch.
* The library counts staged parameter tensors in each recorded runner. Once the count reaches 256, it runs a host backward pass on a fresh scalar leaf detached from the loss. This lets Burn collect unused roots. The caller's model and any pending backward passes keep their own tapes. The update checks the new unit gradient alongside the parameter writes before committing the model and optimizer together.

The count controls frequency per runner. Other runners, failed steps, and user graphs can change the process total. The [tests](../../../../crates/burn/src/_capture/gradient/constraints.rs) keep an unfinished tape live across collection. A [failed update](../../../../crates/burn/src/dqn/_tests/_fits.rs) crosses a collection boundary and then retries. Keep Burn's native distributed service off throughout recording and replay. Even a scalar backward can enter its collectives. The runner checks for that service before preparation and on entry to replay. The caller must also prevent concurrent changes.

## Check the Cost

The [paired run](../../../../crates/bench/measurements/samples.md) (`../ab.csv`) `sweep-paired` compares periodic collection (`b637e3b40391`) to the earlier Rust executable (`ec25bd3d39c4`). Each of three Double DQN tasks used 12 fresh process pairs. Each block ran 43 calls of 12 updates with 17 rows and 31 hidden units. All 36 training pairs matched endpoint clocks within 5%. Q scores, losses, final weights, and actions agreed exactly.

| Task | Median Ratio | P95 Ratio | Throughput | Prior Throughput |
| --- | ---: | ---: | ---: | ---: |
| FrozenLake | 1.000 | 0.908 | 25,545 | 25,148 |
| Cliff | 0.973 | 0.980 | 24,683 | 24,044 |
| Inventory | 0.983 | 1.071 | 24,496 | 24,095 |

Throughput counts transitions per second. Ratios divide time with collection by time without it. Peak host RSS fell from 372.6--373.1 to 345.7--346.2 MiB. The reported device memory stayed at 138 MiB. The gate detected no significant slowdown. The inventory tail estimate still rose by 7%. The [node traces](../../../../crates/bench/measurements/samples.md) (`../traces.csv`) `actor-grad` and `sweep-grad` counted 3,348 and 3,350 kernels for 108 updates. Each trace had 108 graph launches, 972 products, 217 synchronizations, 432 bytes downloaded, and no uploads. The trace clocks differed.

## Repeat the Memory Check

Use a Linux CUDA machine and one fresh test process per row. Run from the repository root. A complete log includes the test result and six samples.

```bash
set -e
work=$(mktemp -d)
features=cuda-graph,cube-loss,cube-adam
for name in mlp_graph mlp_eager residual_graph residual_eager
do
  cargo test --manifest-path crates/burn/Cargo.toml --locked --lib --release \
    --no-default-features --features "$features" \
    "planning::_batch::replay::tests::lifetime::$name" \
    -- --ignored --exact --nocapture --test-threads=1 > "$work/$name.log" 2>&1
done
python3 crates/bench/compare/cubecl/lifetime.py --max-sustained-rss-kib 1024 \
  "sweep=$work/mlp_graph.log" "sweep=$work/mlp_eager.log" \
  "sweep=$work/residual_graph.log" "sweep=$work/residual_eager.log" \
  > "$work/lifetime.csv"
```

The [reader](../../../../crates/bench/compare/cubecl/lifetime.py) scales the previous 3,072 updates to the last 12,288. It takes the smaller growth of the two intervals, floored at zero. A single late rise can escape this test. Inspect `late_rss_kib` as well. The 1,024 KiB example rejects the original build and passes both remedies. Select a limit for the target allocator and host.

To check the candidate upstream fix separately, apply it to a private copy of Burn. Use a separate target directory and a lock file copy for any comparison. The original and patch rows predate periodic collection. Repeating the probe with both remedies active cannot isolate either one.

```bash
set -e
work=$(mktemp -d)
cp -R "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/burn-autodiff-0.22.1 "$work/autodiff"
patch --batch --fuzz=0 -p1 -d "$work/autodiff" < crates/bench/compare/cubecl/autodiff/autodiff-roots.patch
cargo test --manifest-path "$work/autodiff/Cargo.toml" --release --lib runtime::graph::root_tests
cargo check --manifest-path "$work/autodiff/Cargo.toml" --no-default-features --lib
```
