# Stopping a Width-32 Search During Evaluation

On CartPole, stopping at the first decisive batch saved **2,964 of 63,843 real steps** and **5,928 of 51,888 model steps**. All 32 episodes started together. We paid for 11,150 steps in lanes that had yet to finish at the time of the decision. Counting only completed episodes would greatly overstate the savings.

The [sequential study](README.md) asked how much work a prefix of complete episodes would cost. Here we actually stop a running batch. We reproduced every action, episode outcome, and full choice from the original width-32 stream. The early run also matched the full run at every executed action and model call count. The [protocol](batch-plan.md) reuses the same fits and validation seeds. Timing followed a [separate check](batch-timing.md) on the measurement boundaries.

## When to Stop

Evaluate the greedy policy Direct on all 32 starts. Then run depth-one Search on the same 32 starts. After each complete step, [`evaluate_batch_until`](../../../../../src/rl/_evaluation/_batch.rs) reports the number of active rows and all episodes that just finished. A callback with no completed episodes still contributes real work. After any finish, add those returns to the [fixed-budget comparison](../../../../../src/root/_samples/bounded.rs). We use the same [task-wide interval](PLAN.md) for each start, so completions can arrive in any order. An episode still in progress keeps the entire original interval.

Keep Direct once the highest possible final Search mean cannot beat the Direct mean. Choose Search once its lowest possible mean strictly exceeds the Direct mean. Both limits round only after division by 32, just like the full reports. The selected controller stays the same as in the complete validation, including all ties. This guarantee requires a fixed stream and valid limits. It offers no guarantee about performance on later test starts.

## Real Work on Panels C and D

Each task used 16 trained models and 512 validation starts per policy. The full reference includes both policies. Saved steps compare the full run with one complete Direct run plus one bounded Search run. Earlier reports use a different inference width for sequential estimates. The pilot appears separately in the [records](../../../../../crates/bench/measurements/index.md#learning-replay).

| Task | Early Fits | Search Episodes Completed | Steps in Unfinished Lanes | Real Steps Saved | Model Steps Saved | Leaf Rows Saved |
|---|---:|---:|---:|---:|---:|---:|
| Braking | 3 / 16 | 504 / 512 | 59 | 10 / 6,210 | 30 / 7,830 | 15 / 7,254 |
| CartPole | 9 / 16 | 348 / 512 | 11,150 | 2,964 / 63,843 | 5,928 / 51,888 | 5,600 / 50,864 |
| Dispatch | 0 / 16 | 512 / 512 | 0 | 0 / 4,096 | 0 / 5,120 | 0 / 4,608 |

- CartPole seed 9452831 reached step 81 with nine finished Search episodes worth 680 in total. Even if every other episode scored 500, the final mean could reach only 380.625. Direct scored 383.375. The other 23 lanes had already consumed 1,863 steps, bringing Search work to 2,543 of 3,580 real steps.
- For seed 9451814, just four CartPole episodes had finished at step 27. The minimum final Search mean already reached 10.34375 against 9.71875 for Direct. Counting all 756 steps spent in the remaining lanes leaves 209 real steps saved.
- All ten saved Braking steps came from C. Panel D saved none. Dispatch always closes all lanes on the fourth decision. No earlier batch contains a finished episode that could narrow the bounds.

The 4.64% real and 11.42% model savings on CartPole reflect a trade-off between inference width and the amount of work that can still be cancelled. The width-one estimate saved 21.80% and 53.52% respectively. Changing width can alter an action near a tie, as the [inference check](README.md) showed.

## One Timing Pair per Model

We measured only one full and one bounded Search per trained model. Both used the same CPU core, parameters, start order, instrumentation, and policy construction. The full pass always went first. The bounded pass included the certificate checks and returned a choice instead of building a final report. The table reports milliseconds on an isolated Arm CPU with a single worker and the Rust test profile with optimization disabled. Direct is shared. Columns for the two Search runs exclude that common cost. P95 uses the nearest rank and equals the largest of these 16 observations.

| Task | Direct Total | Full Total | Bounded Total | Full Median / P95 | Bounded Median / P95 |
|---|---:|---:|---:|---:|---:|
| Braking | 43.114 | 89.632 | 88.278 | 5.655 / 6.173 | 5.603 / 6.103 |
| CartPole | 404.518 | 699.515 | 579.318 | 36.225 / 126.201 | 30.297 / 111.983 |
| Dispatch | 21.806 | 57.141 | 56.461 | 3.566 / 3.600 | 3.520 / 3.572 |

Including Direct once, total CartPole validation time fell 10.89% in this run. Dispatch completed exactly the same steps both times, yet the second Search pass took 1.19% less time in total. Fixed order, warm-up, and final report construction can affect these small differences. This single comparison cannot establish a stable speedup.

The driver ran twice. We discarded the first timings before reading the per-model measurements and forced a fresh build of both examples with the same timing boundaries for policy construction. Every recorded field other than duration agreed across the two runs. The [reproduction instructions](../../../../../crates/bench/compare/learning/replay/screen/README.md) include offline verification against the original complete action traces.
