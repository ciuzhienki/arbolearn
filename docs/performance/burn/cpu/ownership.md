# CPU Training and Tensor Ownership

**None of the three changes consistently shortened training across hosts.** On one AArch64 workload, optimizer state reuse saved 6.37% of allocated bytes and parameter borrowing saved 0.67%. All three patches remained private experiments. The repository provides [144 timing rows](../../../../crates/bench/measurements/index.md#burn-cpu-ownership) and reconstruction instructions. It omits the original patches and executables.

**Training slowed during these runs.** [Repeated learner copies](fork.md) kept unused transfer nodes on the original model's graph. Both sides used this path. Warming up for a fixed duration could give the two processes different numbers of copies before timing. The historical comparisons cannot establish steady training rates.

## Changes to Burn Training

- `optimizer` reused the `DynState` allocation in `burn-optim/src/optim/module/base.rs`. For both device migration and the optimizer step, take the payload from an optional slot inside an exclusive `Arc`. Call the original operation and refill the slot if it returns state. Preserve cloning for shared snapshots, rank, and checkpoint format.
- `gate` fused the [ReLU derivative](../../../../crates/burn/src/_network/activation.rs) and bias gradient in [Flex projections](../../../../crates/burn/src/_network/dense/flex.rs). Sum columns from positive zero in row order. Require a tracked bias, matching contiguous float32 matrices, unit column strides, and exclusive access to the incoming gradient. Otherwise keep [Burn's original derivatives](../../../../crates/burn/src/_network/dense/project.rs). The reports lack fallback counts.
- `borrow` changed the [gradient visitors](../../../../crates/burn/src/_adam/check.rs). In `Extract`, call `param.grad_remove` directly. In both `Extract` and `Reduced`, read `param.dtype()` without cloning the tensor through `val()`. Keep the same gradient validation and registration.

Ranges span 12 Double DQN training cases. A is the candidate, B its reference. The last two columns identify executables by SHA-256 prefix.

| Change | Host | Median A/B | P95 A/B | Throughput A/B | A | B |
| --- | --- | --- | --- | --- | --- | --- |
| `optimizer` | x86-64 | 0.898--1.292 | 0.940--1.290 | 0.752--1.211 | `66ee0c72241a` | `0377bdcdb6de` |
| `optimizer` | AArch64 | 0.850--1.049 | 0.884--1.077 | 0.976--1.114 | `72f2410cdeaa` | `6a27dca224c7` |
| `gate` | x86-64 | 0.837--1.075 | 0.820--1.017 | 0.970--1.163 | `42ceb9d17753` | `0a9aecec86f9` |
| `gate` | AArch64 | 0.986--1.102 | 0.980--1.145 | 0.911--1.016 | `0ef4baf53bbf` | `83c04f04b6d2` |
| `borrow` | x86-64 | 0.792--1.157 | 0.841--1.096 | 0.859--1.343 | `35bcea51e05a` | `cc68525286c7` |
| `borrow` | AArch64 | 0.927--1.034 | 0.906--1.039 | 0.940--1.047 | `628e4a5bb74e` | `0bbddf015401` |

**Four optimizer regressions triggered the timing gate.** On x86-64, training P95 rose 13.4% on inventory at 1 × 7, 29.0% on lake at 17 × 31, and 3.2% on lake at 255 × 129. Lake inference P95 at 17 × 31 rose 2.9%. Each lost 11 of 12 pairs (adjusted p = 0.0381).

The `gate` experiment passed every slowdown check. On ARM, inventory P95 rose 14.5% at 17 × 31. The lake median fell 1.19% at 255 × 129, winning 11 of 12 pairs.

**Borrowing had one training gain and two inference regressions.** On ARM, the cliff median at 63 × 95 fell 2.06%, winning all 12 pairs (adjusted gain p = 0.0117). The two run orders gave ratios of 0.981 and 0.978. The P95 gain failed the same check. On x86-64, the median ratio was 1.100 with eight losses. The cliff inference median and P95 each rose about 0.4% on ARM at 255 × 129. Both lost all 12 pairs (adjusted slowdown p = 0.00293 each).

All three patches left the inference code unchanged. These control results limit attribution. Every `gate` inference case exceeded 15% runnable wait on some request. Four ARM inference metrics favored A in all 12 pairs. With longer blocks, `optimizer` and `borrow` peaked below 9.4% inference wait. One `borrow` training request reached 18.2% wait (x86-64 lake, 1 × 7, reference). All others stayed below 15%. We kept every pair. The runs lacked CPU clock samples and a wait limit.

Burn 0.22.1 normally visits a stored weight and its adapter factors separately. `grad_remove` skips frozen, detached, and packed values. A custom module that passes a wrapped parameter directly to `visit_float` can expose a difference. Borrowing sees the stored base, while `val()` applies the transformation. The frozen-layer tests do not establish equivalent gradients or data types for that case.

## Allocation Check

Separate AArch64 [heap profiles](../../../../crates/bench/compare/training/control_profile.py) used lake, batch 23, and hidden width 53. Subtract the counters at call 7 from those at call 31 and divide by 24. Each six-call block gave the same savings. Live bytes and object counts matched at all five snapshots.

| Operation | Updates | Optimizer Objects Saved | Optimizer Bytes Saved | Borrow Objects Saved | Borrow Bytes Saved | Replay SHA-256 Prefix |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Train | 1 | 0 | 0 | 8 | 784 | `288caf37f1cd` |
| Train | 12 | 88 | 84,480 | 96 | 9,408 | `e7f0fc1c6c59` |
| Train | 37 | 288 | 276,480 | 296 | 29,008 | `0bb075937f91` |
| Infer | 0 | 0 | 0 | 0 | 0 | `0bb075937f91` |

Each reference averaged 15,440 allocations and 4,337,083 bytes per 37-update fit. The borrowing counts match skipping a dispatch wrapper and stride vector per tensor for four tensors from the first update. State reuse started on the second update because the optimizer began empty. Shared snapshots can change these costs.

## Reconstruct the Comparison

Use Rust 1.100.1 and Burn 0.22.1. The `gate` patch (`57600b27d5d0`) passed seven projection tests per host. Both `optimizer` (`cd376070c1fc`) and `borrow` (`83e47df1b8e5`) passed 200 library tests on x86-64 and 201 on ARM, with one ignored on each. Three extra x86-64 optimizer tests covered Adam storage and snapshot isolation, optional state removal and rank changes, and type mismatches.

Run `cargo build --offline --release --manifest-path crates/burn/Cargo.toml --features cpu-fast,mlp-plan --example q_control` for each side. For `optimizer`, use the same private `burn-optim` path via `[patch.crates-io]`. Set `candidate` and `reference` to the saved binaries. Use a fresh `report` for each batch × width pair (1 × 7, 17 × 31, 63 × 95, 255 × 129). Set `predictions` to 311 for `gate` and to 10001, 8401, 5801, and 5001 respectively for the others. Set `order` to 417291 for `borrow` and 882791 otherwise.

```sh
taskset -c 2 python3 -B crates/bench/compare/training/control.py "$candidate" \
    --reference "$reference" --engine burn --boundary fit --first-operation train \
    --task lake cliff inventory --method double --seed 41 --workers 1 --steps 35 \
    --batch "$batch" --hidden "$width" --sync 8 --blocks 12 --isolate-workers \
    --warmup 3 --warmup-ms 115 --repeat 43 --infer-repeat "$predictions" \
    --order-seed "$order" --diagnostics --gate --json "$report"
```

Full workload and replay digests matched across hosts and experiments by task and size. Both sides agreed on all reported Q values, losses, online and target weights, policy scores, and repeat checks for this seed.

The CSV identifies the first build per process pair in `first`. Take the median of the 12 A/B ratios in each `pairs_ns` column (block medians or nearest-rank P95s). Other times pool calls per side. Throughput uses the pooled median and counts transitions or predicted states per second. RSS is peak worker memory.

Apply the [one-sided sign test and Holm correction](../../../../crates/device/bench/_regression/paired.py). Count ratios above one for `gate_p` (12 tests per host, change, and size) and below one for exploratory `gain_p` (48 tests per change and operation). Keep ties in the denominator. The lowest adjusted training gain p was 0.1523 for `gate`, 1 for `optimizer`, and 0.0117 for `borrow`.
