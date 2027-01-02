# Two Measurements of a Transferred Skill

## A Controller With Its Own View

Use the [source fit](../../../../examples/common/transfer.rs) unchanged. Freeze one skill discovered from 16 search episodes on a 12-cell lake. Its teacher uses 16 MCTS visits, a converged critic, and the source dynamics. The target learns only from interaction. No target transition table or value function supplies an action at training, selection, or evaluation time.

The [first experiment](../../../../crates/bench/compare/options/projection/mod.rs) uses block 1999 for smoke, 2001 through 2008 for the first panel, and 2009 through 2016 for the second. Each fit is one task and block. For block b use consecutive seeds from the offsets below. Reuse the same seeds across tasks and policies. Each episode has at most 64 physical transitions. Discount by 0.97 per transition with no final bootstrap.

| Phase | First Seed | Episodes |
| --- | --- | ---: |
| Uniform training shared by both views | `100000 * b` | 4,096 per fit |
| Validation | `100000 * b + 10000` | 256 per policy |
| Test | `100000 * b + 20000` | 1,024 per policy |

Use these 14 targets without changing the controller.

| Targets | Observations for the Transferred Skill |
| --- | --- |
| Dry and slippery source corridors | Identity on the original one-row grid |
| Dry and slippery two-row grids | Column within either row. Use an open upper row or put a hole at column five. Start at the upper left and finish at the upper right. |
| Dry and slippery three-row bend | Column in any of three rows. Put holes at columns four and seven in the first and second rows. Start at the upper left and finish at the lower right. |
| Dry and slippery cliff | Column in any row, including the start. Reverse the four action IDs. |
| Standard 4×4 and large 8×8 slippery lakes | Align the right edge to source column 11. |
| Visible and hidden key | Map states 0, 1, 2, 3, 4 to 9, 10, 11, 10, 11. Primitive 0 means right and 1 means left. The hidden target already identifies 4 with 2 before any projection. |

Columns start at zero. The custom lakes use move probabilities 1 and 0.9. Other grids keep their native dynamics. The key uses the [selection study](../option-selection/) round trip. The learner never reads its branch table. These hand-written coordinate maps are part of the experiment. No automatic task alignment is assumed.

Replay each training trajectory once in each view. Use the [existing first-visit estimator](../../../../examples/options/observed.rs) separately for the original and projected keys. Select the primitive with the largest mean discounted return among first visits. Draw uniformly among ties in physical slot order. Draw uniformly from all legal primitives at any key missing even one action sample. Index policy draws by physical time, including the draws displaced by skills. Keep reset and dynamics streams paired.

| Arm | Primitive Actor | Skill |
| --- | --- | --- |
| U | Uniform | None |
| P | Original observations | None |
| G | Entire environment projected | None |
| W | G | Source skill in the projected environment |
| L | P | Source skill through the local projection |
| N | P | Local projection with east and west interchanged inside the skill |

The actor decides at each boundary. If the skill is available, query a separate deterministic copy for its first command. Invoke the skill only on agreement. Once invoked, let it run to completion, termination, or the physical deadline. Validate W against G. Validate L and N independently against P. Retain each only on a strictly positive mean paired gain. The choice uses all 256 validation pairs before evaluation. Preserve every raw candidate.

## Checking a Commitment in Progress

The first experiment identified harmful commitments. The [follow-up](../../../../crates/bench/compare/options/projection/review.rs) replays all 16 original blocks as a diagnostic. It reserves blocks 2101 through 2108 and 2109 through 2116 for two replications. Use 2099 only for smoke. Keep the same source, tasks, training procedure, seed offsets, and first-command agreement. The same actor P sees the original target observations throughout.

| Arm | Additional Comparisons During Each Invocation |
| --- | --- |
| P | Primitive decisions only |
| L | None after the first command |
| S | Compare just before the second command |
| R | Compare before commands 2, 4, 8, 16, 32, and 64 |
| F | Compare every continuation |

Count commands anew on each invocation. Compare only proposed actions. A skill that returns control voluntarily incurs no comparison. At a comparison, preview what P would do at this physical time. If the skill disagrees, interrupt before taking the command and resume the actor on the same observation with the same draw. Check the full physical action sequence of F against P on every validation and test episode. F serves only as a control.

For each fit, V selects the largest positive mean validation gain over P among L, S, and R in that order. Keep P on a tie with zero. A repeats the first study's validation choice between P and L on the same pairs. Compute both choices before consulting test outcomes. V and A reuse the selected policy's test row and require no extra test episodes.

Count training once per fit in each run. Count all validation and evaluation transitions separately, including episodes with no invocation. V pays for P, L, S, and R in validation. The experiment also pays for F. A pays for P and L only. Count actor queries as outer decisions plus comparisons during execution. Count first-command previews separately from controller queries during execution. Equal episode limits can lead to different realized costs.

## Scoring

Both experiments measure held-out sample means. Treat an episode difference as zero if its magnitude is at most `64 * f64::EPSILON * (1 + abs(a) + abs(b))` for the two returns a and b. This removes rounding differences from grouping physical steps. Keep these zeros when estimating the mean and its paired standard error. Count a fit as tied if the difference in mean test return is at most `1e-10 * (1 + abs(reference))` in magnitude. The fit tolerance applies to reporting only. Selection uses strictly positive validation gains.

For a given task, use one paired difference per block to measure variation over fitted policies. Report its sample standard deviation divided by the square root of the number of blocks. The per-fit standard errors in the raw files use the 1,024 paired test episodes instead. Keep return units separate across tasks. A larger sample mean on one fit does not establish a population gain.
