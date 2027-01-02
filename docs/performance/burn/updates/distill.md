# Replaying Search Distillation on CUDA

**The graph reduced P95 and increased throughput in all 48 paired blocks. Median latency improved in 46.** Each MLP had one reversal. The residual network had only five pairs with comparable sampled clocks. These CUDA measurements compare two Burn learners on synthetic search labels. They do not measure JAX, environment reward, or policy quality.

## What Changed in Training

[`CudaDistiller`](../../../../crates/burn/src/ppo/_distill/replay.rs) borrows an actor and its shuffle stream. The ordinary distiller and the graph both receive the same transitions through `Learner::update`. The graph records the full-batch gradient once. The public learner uses `cuda-graph,cube-adam,cube-loss`. Only the timing probe requires `profile-graph`. Labels, legality masks, model parameters, and Adam moments stay live. Both modes commit each successful optimizer step and execute short tails eagerly.

Each [test process](../../../../crates/burn/bench/graph/distill.rs) initialized two independent learners with seed 109. They used identical shuffled orders from separate seed-127 streams and shared fresh observations from seed 107. Two actions were legal. The teacher put mass 0.75 on a rotating action and 0.25 on action 1. The value target was the first input coordinate minus the second. Each fit ran two shuffled epochs of four full batches and a one-row tail. The graph submitted eight recorded gradients per fit.

Each shape ran in two fresh processes starting in opposite orders. One pair comprised 64 synchronized fits in one mode followed by 64 in the other. The first mode alternated between pairs. Pairs 0 and 1 warmed both learners. Pairs 2 through 9 provide 16 measured pairs per shape. They share two processes and one training seed.

## Performance and Agreement

Each [pair record](../../../../crates/bench/measurements/index.md#burn-cuda-updates) includes both block medians, nearest-rank P95 (rank 61), and fresh rows divided by summed fit time. Timers included label validation, packing, shuffling, ten optimizer steps, and a final device wait. Data generation, the preceding wait, scheduler scans, and exports fell outside fit timers. The table gives medians of block statistics, eager → graph. Shapes list inputs, hidden width, and action count. The residual network had one block and an image of 1 × 8 × 1.

| Network | Batch / Rows per Fit | P50 in Milliseconds | P95 in Milliseconds | Fresh Rows per Second | Recording Time in Milliseconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP 2 × 31 × 3 | 17 / 69 | 9.755 → 5.735 | 12.363 → 7.544 | 6,576 → 11,556 | 335--336 |
| MLP 11 × 67 × 7 | 23 / 93 | 10.100 → 5.957 | 12.932 → 8.003 | 8,524 → 14,852 | 345--496 |
| Residual 8 × 8 × 5 | 16 / 65 | 18.404 → 8.543 | 22.390 → 10.702 | 3,343 → 7,144 | 2,455--2,740 |

Recording began after creating both models and checking their initial weights. Adding recording to all 640 graph fit timers, including warmups, gave 40--58% of the eager fit total across the six processes. These totals exclude gaps between fits and process startup. All 640 mean losses per learner and all exported weights agreed exactly between modes. The three shapes exported 221, 1,348, and 1,608 weights.

Ratios below divide graph by eager within each pair before taking the median. CPU time sums scheduled time across threads present at both boundaries. Threads can run concurrently.

| Network | P50 Ratio | P95 Ratio | Throughput Ratio | CPU Time Ratio | Matched Clocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP 2 × 31 × 3 | 0.585 | 0.602 | 1.766 | 0.543 | 16/16 |
| MLP 11 × 67 × 7 | 0.587 | 0.597 | 1.741 | 0.548 | 16/16 |
| Residual 8 × 8 × 5 | 0.467 | 0.478 | 2.178 | 0.413 | 5/16 |

## Clocks and Regressions

Device samples cover the interval from the first timed fit start to the final fit end of each block. A pair matched when the two median SM clocks differed by at most 5% of the higher clock. The 716 MLP readings were all 585 MHz. Residual readings spanned 585--915 MHz. Its five matched pairs gave P50, P95, and throughput ratios of 0.467, 0.479, and 2.175. All four matches above 585 MHz ran the graph first. High-clock coverage remains limited. Sampled device memory was 133 MiB for each MLP and 121 MiB for the residual network, with both learners resident together.

In the graph-first processes, P50 rose from 9.721 to 12.007 ms in run 1 pair 2 and from 10.137 to 11.516 ms in run 3 pair 8. Graph threads spent 46.2% and 44.4% of their demand waiting to run, compared with 21.8% and 19.4% for eager. This fraction divides runnable time by runnable plus scheduled time. These were the only graph blocks above 30%. Both still improved P95 and throughput. Scheduling may contribute to these reversals. The cgroup CPU counter recorded a median of only 0.38% of the sampled process CPU time. Its zero throttle counts cannot establish whether the process encountered a quota.

## Reproduce

Use Bash on an idle single-GPU Linux host with the CUDA build dependencies installed. Run from the repository root. The measured build passed 35 PPO tests and compiled the teacher example. The two ignored timing tests ran separately in each shape. The [offline reducer](../../../../crates/bench/compare/cubecl/distill.py) checks pairing and numerical agreement and retains all measured blocks.

```bash
set -euo pipefail
out=$(mktemp -d)
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ARBOLEARN_TEST_CUDA=1
features=profile-graph,resident,cube-adam,cube-root,cube-loss,cube-lt,mlp-plan
flags=(--manifest-path crates/burn/Cargo.toml --release --locked --no-default-features --features "$features")
cargo test "${flags[@]}" --lib -- ppo:: --test-threads=1 2>&1 | tee "$out/build.log"
cargo test "${flags[@]}" --doc -- CudaDistiller
exe=$(sed -n 's/.*Running unittests .* (\(.*\))/\1/p' "$out/build.log" | tail -1)
test -x "$exe"
TZ=UTC nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used \
  --format=csv,noheader,nounits -lms 50 > "$out/sm.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" || true' EXIT
logs=()
for shape in mlp,2,31,3,17,69 mlp,11,67,7,23,93 residual,8,8,5,16,65; do
  export ARBOLEARN_TEACHER_SHAPE="$shape"
  for order in ge eg; do
    log="$out/$shape-$order.log"
    "$exe" "ppo::_distill::replay::timing::search_interleaved_$order" \
      --ignored --exact --nocapture --test-threads=1 > "$log" 2>&1
    logs+=("$log")
  done
done
kill "$monitor" 2>/dev/null || true
wait "$monitor" || true
trap - EXIT
python3 crates/bench/compare/cubecl/distill.py --clocks "$out/sm.csv" "${logs[@]}" > "$out/distill.csv"
echo "$out"
```
