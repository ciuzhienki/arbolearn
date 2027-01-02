# Where to Ask for Search Labels

A CartPole student learned more from states it visited than from a second random sample in all 24 comparisons across three views and eight blocks. On Pendulum, five of eight blocks with full observations improved, yet **mean return fell by 36.16**. Two large losses outweighed several small gains. Keep the collection policy explicit.

## Real Returns

The [protocol](protocol.md) and [checksum](protocol.sha256) predate this panel. An initial student learns from 1,024 random transitions. Starting from that same checkpoint, each continuation adds 1,024 examples collected by a different policy. Uniform samples random actions, Student uses the initial student, and Teacher executes MCTS. **MCTS supplies every label** and always sees the full observation. Each column below reports the resulting student's return. MCTS itself appears separately under Work.

S, U, and T denote Student, Uniform, and Teacher. Differences are means with paired standard errors across eight blocks. Blocks and Starts count gains and losses of S over U out of eight and 256 respectively. Ties contribute to neither. Starts share fitted networks and give descriptive counts only. Worst gives the minimum change on one start.

| Task and View | Initial | Uniform | Student | Teacher | S − U | T − U | S − T | Blocks | Starts | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position | 9.68 | 9.84 | 21.96 | 9.60 | +12.129 ± 0.743 | -0.238 ± 0.092 | +12.367 ± 0.722 | 8/0 | 232/0 | 0.00 |
| Cart History | 13.82 | 16.96 | 19.64 | 23.40 | +2.688 ± 0.346 | +6.441 ± 1.214 | -3.754 ± 1.222 | 8/0 | 184/21 | -5.00 |
| Cart Full | 14.78 | 17.30 | 19.64 | 52.71 | +2.348 ± 0.560 | +35.418 ± 4.604 | -33.070 ± 4.720 | 8/0 | 200/7 | -2.00 |
| Pendulum Position | -1183.19 | -1203.19 | -1198.10 | -1170.55 | +5.089 ± 35.365 | +32.635 ± 35.329 | -27.546 ± 42.078 | 6/2 | 97/77 | -1019.39 |
| Pendulum History | -1326.57 | -1291.46 | -1328.28 | -1352.97 | -36.821 ± 30.614 | -61.510 ± 35.622 | +24.689 ± 26.499 | 5/3 | 139/53 | -1257.38 |
| Pendulum Full | -1326.38 | -1291.52 | -1327.68 | -1352.36 | -36.161 ± 30.484 | -60.835 ± 35.434 | +24.674 ± 26.009 | 5/3 | 139/52 | -1310.66 |

Each block entry is the mean of 32 paired changes for Student minus Uniform. The [archive](../../../../measurements/index.md#representation-auxiliary) preserves all 210 individual decreases, including the 1,310.66 point loss with full observations. Results across views share starts and data. Treat these as paired comparisons within each view.

| Task and View | Block 0 | Block 1 | Block 2 | Block 3 | Block 4 | Block 5 | Block 6 | Block 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position | +9.125 | +12.656 | +10.094 | +14.000 | +15.375 | +13.406 | +11.219 | +11.156 |
| Cart History | +1.344 | +1.281 | +2.531 | +3.344 | +2.812 | +2.688 | +4.062 | +3.438 |
| Cart Full | +1.094 | +0.938 | +1.906 | +3.250 | +1.281 | +4.438 | +4.781 | +1.094 |
| Pendulum Position | +53.081 | +91.923 | +48.151 | +61.554 | -38.207 | +15.202 | +32.843 | -223.834 |
| Pendulum History | -20.755 | +18.048 | +10.729 | -215.381 | +1.109 | +28.448 | +6.589 | -123.353 |
| Pendulum Full | -20.498 | +17.195 | +13.147 | -214.465 | +0.828 | +29.479 | +6.300 | -121.279 |

Teacher collection gives a useful control. On CartPole it gained 35.42 over Uniform with velocity sensors and lost 0.24 with position alone. A teacher can visit a useful region while relying on information a student lacks. These comparisons change the state distribution. They cannot establish whether extra history or different training would close the remaining gap.

## Does Agreement Predict Control?

Entries give percent agreement with MCTS and mean cross entropy. Random uses fresh uniform trajectories. Pilot uses fresh trajectories of the initial student. Each check contains 512 examples per block. All continuations in a view use the same checks. Neither check guides training.

| Task and View | Random Initial | Random Uniform | Random Student | Random Teacher | Pilot Initial | Pilot Uniform | Pilot Student | Pilot Teacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position | 87.01 / 0.353 | 88.65 / 0.262 | 86.65 / 0.327 | 87.70 / 0.305 | 69.07 / 0.555 | 71.92 / 0.601 | 86.40 / 0.301 | 68.29 / 0.584 |
| Cart History | 89.77 / 0.290 | 92.87 / 0.166 | 92.58 / 0.181 | 91.92 / 0.210 | 79.35 / 0.424 | 84.11 / 0.284 | 88.96 / 0.231 | 83.98 / 0.314 |
| Cart Full | 91.58 / 0.273 | 95.97 / 0.123 | 95.48 / 0.126 | 94.65 / 0.159 | 81.69 / 0.454 | 93.38 / 0.233 | 93.09 / 0.201 | 88.67 / 0.250 |
| Pendulum Position | 70.34 / 0.759 | 70.17 / 0.754 | 69.46 / 0.766 | 68.31 / 0.826 | 76.00 / 0.738 | 76.29 / 0.722 | 77.83 / 0.681 | 74.85 / 0.761 |
| Pendulum History | 87.45 / 0.423 | 90.53 / 0.305 | 88.79 / 0.332 | 87.18 / 0.348 | 89.45 / 0.492 | 90.55 / 0.355 | 90.48 / 0.301 | 90.43 / 0.336 |
| Pendulum Full | 87.48 / 0.423 | 90.55 / 0.305 | 88.82 / 0.332 | 87.23 / 0.347 | 89.62 / 0.488 | 90.80 / 0.352 | 90.62 / 0.298 | 90.70 / 0.332 |

On CartPole with position alone, the initial policy agreed with 87.01% of random labels and only 69.07% on its own states. Student collection raised the second score to 86.40% and improved control. On fully observed CartPole the student trained on teacher trajectories had **lower** agreement than Uniform on both checks yet achieved the highest return. Neither set describes all states reached after training.

## Work

The [collector](../../../../../burn/bench/auxiliary/collection.rs) uses eight lanes. A [policy adapter](../../../../../../src/rl/wrappers/_policy.rs) keeps the original observations while the teacher sees its legal actions and the student receives scaled features. Feature scales stay fixed after the first set. The [optimizer checkpoint](../../../../../burn/src/supervised.rs) includes Adam state. The initial fit takes 256 updates. Each continuation takes 512 more with the two sets shuffled together. That gives 24,576 training examples in batches of 32 per complete fit.

For each fit, Uniform, Student and Teacher below count simulated transitions to label both sets, summed over eight blocks. Each uses 16,384 real transitions and as many teacher roots. Each root receives 128 visits. Early terminals can reduce model calls. Student additionally predicts 1,024 actions per block to collect the second set. Teacher reuses the recommended action as the label. Its root seeds follow the actor streams. Uniform and Student label their saved rows with a separate common stream.

Random Check and Pilot Check charge for simulations at 4,096 roots each with one real step per root. Pilot also needs 512 initial student predictions per block. Each evaluated student scores 1,024 diagnostic rows per block. Steps count real decisions in deployment with one student prediction per decision. The first set, Uniform, Teacher and Random Check are shared across views. Count shared work only once when costing the experiment.

| Task and View | Uniform | Student | Teacher | Random Check | Pilot Check | Initial Steps | Uniform Steps | Student Steps | Teacher Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart Position | 571304 | 571238 | 619032 | 144150 | 145058 | 2477 | 2518 | 5623 | 2457 |
| Cart History | 571304 | 609328 | 619032 | 144150 | 163678 | 3538 | 4341 | 5029 | 5990 |
| Cart Full | 571304 | 626024 | 619032 | 144150 | 173262 | 3784 | 4428 | 5029 | 13495 |
| Pendulum Position | 2097152 | 2097152 | 2097152 | 524288 | 524288 | 51200 | 51200 | 51200 | 51200 |
| Pendulum History | 2097152 | 2097152 | 2097152 | 524288 | 524288 | 51200 | 51200 | 51200 | 51200 |
| Pendulum Full | 2097152 | 2097152 | 2097152 | 524288 | 524288 | 51200 | 51200 | 51200 | 51200 |

These student prediction counts per view and task follow from the checked collection lengths and the number of checks. Deployment adds the corresponding Steps column above.

| Stage | Student Collection | Uniform Collection | Teacher Collection | Pilot Collection | Scoring Each Fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Student prediction rows per block | 1024 | 0 | 0 | 512 | 1024 |
| Student prediction rows across blocks | 8192 | 0 | 0 | 4096 | 8192 |

The original planner also runs once per start and task, shared across views. It searches at each real step.

| Task | MCTS Return | Real Steps | Simulated Transitions |
| --- | ---: | ---: | ---: |
| Cart | 86.98 | 22267 | 881064 |
| Pendulum | -1170.68 | 51200 | 6553600 |

## Repeat

Run from the repository root. Omit `--raw` for archive verification only. A different backend can change actions and break byte equality.

```sh
d=crates/bench/compare/representation/auxiliary
(cd "$d/collection" && sha256sum -c protocol.sha256 blocks.sha256)
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo run --release --locked --manifest-path crates/burn/Cargo.toml \
  --no-default-features --features cpu-fast,search --example auxiliary \
  -- --collection > collection.jsonl
python3 -BS "$d/collection.py" --readme --raw collection.jsonl
python3 -BS "$d/collection.py" --pairs
```
