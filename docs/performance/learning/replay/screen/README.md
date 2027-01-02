# Certifying the Choice of a Depth-One Controller

On the [existing validation starts](../README.md), completing Direct first and checking for **either** winner after each Search episode would have saved 53.52% of CartPole model steps and 21.80% of its environment steps at width one. The same schedule saved 3.72% and 1.56% on Braking. All decisions matched the full comparison at their own width. These are prefix costs from full evaluations. No wall-clock speedup was measured.

A [follow-up at width 32](batch.md) measures what remains possible after all lanes have started. It accounts for every action in unfinished episodes.

The [width comparison](width/README.md) examines every cap from one to 32. It checks whether changing the number of active lanes preserves each action and when saving environment steps can justify more inference calls.

## What the Certificate Covers

Direct chooses from the network's legal scores. Search expands every legal action once and ranks the resulting backups. Each competes on the same fixed 32 starts. We reused the pilot and all 16 fitted policies per task from panels C and D. The [protocol](PLAN.md) fixes the ranges and the evaluation order. All outcomes come from validation. The pilot stays out of pooled results.

For each unfinished policy, bound its final mean by filling its remaining slots with the lower or upper return allowed at each start. Sum binary64 rewards exactly and round to binary64 only when dividing by 32. The [Rust implementation](../../../../../src/root/_samples/bounded.rs) and an independent rational reconstruction agreed on the first stopping position, both counts, all four endpoints, and the winner in 408 comparisons at each width. This includes four schedules, two bound sets, and 51 fits.

- Direct wins when its lowest possible reported mean is at least the highest possible mean for Search. The first policy wins ties under [`select_by_return`](../../../../../src/rl/_evaluation/_selection.rs).
- Search wins only when its lowest possible mean strictly exceeds the highest possible mean for Direct.
- Skipping a suffix is safe only if observed rewards belong to the same fixed evaluation streams and every remaining bound is valid. The certificate concerns this panel alone. Dispatch seed 9453057 still chooses Search despite its lower test reward.

All bounds follow from task definitions. CartPole pays one per step and cannot fail in the first seven transitions, giving [8, 500]. Dispatch uses the [shortest and longest jobs first](../../../../../crates/burn/examples/dispatch.rs) to bound completion costs exactly for known durations. [Braking](../../../../../crates/burn/examples/braking.rs) uses telescoping distance, a speed limit, and the earliest feasible stop. Its global interval is approximately [−3.64, 2.2]. The [derivation](PLAN.md) includes allowances for f32 observations and binary64 arithmetic. Start-specific intervals require **all reset observations up front**. Counts below charge real transitions and model calls. They exclude reset and bookkeeping costs.

## Costs at Width One

The primary schedules are **Direct first**, which only stops a losing Search early, and **Pairs**, which can certify either winner after each complete pair. The two secondary schedules check both certificates after completing Direct and each Search (**Both**), or after each individual episode in paired order (**Alternating**). Each order preserves start IDs within each policy. A Search model step simulates one action. A leaf row scores a live successor. A Direct step uses one root row.

Each task has 1,024 full validation episodes across C and D. Full costs in environment steps, model steps, and leaf rows were respectively 6,210 / 7,830 / 7,254 for Braking, 63,688 / 51,888 / 50,864 for CartPole, and 4,096 / 5,120 / 4,608 for Dispatch. The table shows savings using reset information. Percentages are ratios of totals. Early counts are out of 16 fits.

| Task | Schedule | Early | Episodes Saved | Real Steps Saved | Model Steps Saved | Leaf Rows Saved |
|---|---|---:|---:|---:|---:|---:|
| Braking | Direct first | 2 | 5 | 23 (0.37%) | 69 (0.88%) | 63 |
| Braking | Pairs | 5 | 20 | 192 (3.09%) | 174 (2.22%) | 162 |
| Braking | Both | 7 | 18 | 97 (1.56%) | 291 (3.72%) | 269 |
| Braking | Alternating | 7 | 22 | 202 (3.25%) | 204 (2.61%) | 189 |
| CartPole | Direct first | 3 | 49 | 4,662 (7.32%) | 9,324 (17.97%) | 9,226 |
| CartPole | Pairs | 9 | 74 | 13,472 (21.15%) | 6,668 (12.85%) | 6,594 |
| CartPole | Both | 9 | 176 | 13,886 (21.80%) | 27,772 (53.52%) | 27,420 |
| CartPole | Alternating | 9 | 80 | 13,982 (21.95%) | 7,688 (14.82%) | 7,602 |
| Dispatch | Direct first | 0 | 0 | 0 | 0 | 0 |
| Dispatch | Pairs | 14 | 102 | 408 (9.96%) | 510 (9.96%) | 459 |
| Dispatch | Both | 14 | 73 | 292 (7.13%) | 730 (14.26%) | 657 |
| Dispatch | Alternating | 14 | 107 | 428 (10.45%) | 560 (10.94%) | 504 |

The Both schedule saved 71 real and 213 model steps on Braking using only task-wide bounds. It saved 68 real and 170 model steps on Dispatch. CartPole results stayed the same. The value of reset information depends on how tightly it constrains the possible returns. Search won every Dispatch validation. A one-sided check for a losing challenger could never help there.

### Cases and Limits

- Braking seed 9451701 stopped Search after 28 episodes. The maximum possible mean for Search was 1.76628, below the 1.76935 achieved by Direct. On 9452492 Search instead secured a lower mean of 0.99798 against 0.99387 after 27. Only the two-sided check saved those last five Search episodes.
- CartPole seed 9452831 retained Direct after 32 Direct and ten Search episodes. Its 378.59375 exceeded Search's maximum 374.71875. Pairs needed 22 of each and saved 5,733 real steps, versus 2,589 with Both. Both saved 5,178 model steps, versus 2,224 with Pairs. On 9453396, the minimum mean for Search reached 44.0625 against 42 for Direct after 13 Search episodes. The tie at 9.28125 on 9452605 required all 64 episodes.
- CartPole savings varied sharply. Pairs avoided 763 of 13,264 real steps in C and 12,709 of 50,424 in D. Both saved 12,246 of 18,680 model steps in C and 15,526 of 33,208 in D. Training seeds share environments and repeated schedules share fits.
- Dispatch seed 9452153 needed 28 Search episodes with task-wide bounds and 16 with known durations under Both. The adverse seed 9453057 required all 32 despite known durations.

## Batch Width Can Change the Policy

The original width-32 runs reproduced every archived validation mean, count, and choice. At width one, three Direct trajectories changed on CartPole. Search remained identical on all 1,632 starts including pilot. Every winner stayed the same. For seed 9452831 the Alternating certificate moved from 22 Direct and 21 Search episodes at the original width to 22 of each at width one. At width 32 work on skipped episodes has already started. The offline prefix calculation for those records gives no operational savings guarantee.

The [diagnostic](FOLLOW-UP.md) replayed the first differing decision with identical observations, parameters, and pre-decision random streams. A batch loses lanes as episodes finish. The table gives the live width and zero-based slot, start, and decision. In every case the wider call chose action 1 and the singleton chose 0. All gaps are Q(1) minus Q(0). The reference evaluates the exported f32 weights and state as exact rationals through the two affine layers and ReLU. This measures rounding in inference, independent of whether the network predicts a useful value.

| Fit | Start | Decision | Width / Slot | Wide Gap | Single Gap | Reference Gap | Steps Wide / Single |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9452831 | 17 | 218 | 27 / 12 | 0 | −9.537e−7 | −7.365e−8 | 500 / 347 |
| 9453170 | 25 | 152 | 24 / 18 | +9.537e−7 | 0 | +1.218e−8 | 500 / 500 |
| 9453396 | 22 | 31 | 32 / 22 | 0 | −1.907e−6 | −2.094e−6 | 56 / 54 |

The [greedy rule](../../../../../src/rl/control.rs) shares equal maxima uniformly. Each change created or removed a tie. Repeating each input in every slot at widths 2 through 32 reproduced its wider scores. In the existing [explicit reduction mode](../../../../../crates/burn/src/_network.rs) every repeated row at widths 1 through 32 matched ordinary singleton scores. Enabling that mode only for frozen inference reproduced **every** standard singleton action, label, and cost at both widths. The second fit still had a tie despite a positive reference gap. Neither setting guarantees the exact ranking or invariance on other models and devices.

For replication, each of the four full panels used 3,264 validation episodes, 72,039 model steps, and 69,794 leaf rows. Standard width 32 used 80,698 real steps and 46,609 Direct rows. Each other panel used 80,543 and 46,454. The four panels share 51 training runs of 4,096 real transitions each. The three shape probes added 3,254 inference rows. These are costs of one reproduction of the [archived data](../../../../../crates/bench/measurements/index.md#learning-replay). The earlier exploratory passes are excluded.

[Reproduce the comparisons and export individual cases](../../../../../crates/bench/compare/learning/replay/screen/README.md).
