# Why Duplicated Actions Changed Search

**The change in the first shortlist accounts for most of the observed action switches on the slippery cliff.** Of 12 roots that changed their physical move there, the original four-slot search had eliminated the new move in all 12. In 11 of them the eliminated action still had the highest final Q among all slots in that tree.

The [option study](../option-commitment/) found an unexpected gain after adding a duplicate action. The [follow-up protocol](protocol.md) held search at 16 visits and froze its interventions before using new fit seeds. An explicit duplicate always has the same reward, discount, successor distribution, and execution as its primitive. A real option with a matching first command can have different consequences.

## What Changed

P uses four equally weighted primitives. Each other arm changes only states where the transferred skill can start. The first label series duplicates right. The second rotates left, down, and up by block. Both use the same training model per task and block.

| Arm | Root | Interior | Relative Weight on the Copied Command |
| --- | --- | --- | --- |
| P | Four slots | Four slots | 1 |
| W | Four slots | Four slots | 2 |
| S | Five slots | Five slots | ½ + ½ |
| X | Five slots | Five slots | 1 + 1 |
| R | Mask the copy | Five slots | 1 at the root, 1 + 1 inside |
| C | One representative per class | One representative per class | 1 from projecting S |

Other primitives have weight 1. W and X give the copied command 2/5 of the total weight. P, S and C give it 1/4. The same empirical model, state estimates, seed, and visit limit feed every search. All policies are stationary and cached. Only after freezing them do we score exact discounted return J from reset over 64 physical steps.

## Paired Results

The [first](../../../../crates/bench/measurements/index.md#general-option-aliases) and [second](../../../../crates/bench/measurements/index.md#general-option-aliases) panels each contain eight blocks on ten tasks. A fit is a task and block pair. The two label series and the ten tasks in each block share seeds. The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) reports each task, series and panel separately, with means, paired sample standard errors over eight blocks and worst cases. Counts below describe observed fits. Each cell gives improvements, ties, and losses against P.

| Arm | Right, Blocks 221--228 | Right, Blocks 229--236 | Rotating, Blocks 221--228 | Rotating, Blocks 229--236 |
| --- | ---: | ---: | ---: | ---: |
| W | 3 / 55 / 22 | 2 / 57 / 21 | 2 / 76 / 2 | 1 / 77 / 2 |
| S | 6 / 74 / 0 | 4 / 76 / 0 | 6 / 74 / 0 | 4 / 76 / 0 |
| X | 6 / 74 / 0 | 4 / 76 / 0 | 6 / 74 / 0 | 4 / 76 / 0 |
| R | 0 / 80 / 0 | 0 / 80 / 0 | 0 / 80 / 0 | 0 / 80 / 0 |

All gains for X and S occurred in the same ten slippery cliff fits. Splitting class weight across slots left the effect intact in sign. X produced the same physical policy for both label series on every fit. S varied in magnitude on the slippery cliff in block 236. Its gain was 0.188336 for right and 0.181957 for left. Changing interior menus alone in R altered 32 moves on the dry lakes in each series but left all J unchanged.

**The weight-only control lost all 16 dry middle-hole fits when right was doubled.** W walked right once, then chose up against the top boundary until timeout. J fell from 0.693842 to zero. W also lost all 16 slippery middle-hole fits, seven slippery far-hole fits and four slippery cliff fits in this series. Summing the prior mass of two full-weight copies onto one representative keeps this change in weight.

## Reading the Same Trees

With four slots, [sequential halving](../../../../src/alloc/_halving.rs) gives each action two visits before the first elimination. With five slots it gives each one. A multi-outcome action's first visit evaluates the [model expectation](../../../../src/rl/planning/finite.rs). Its second explores an individual outcome. A change of one visit can therefore alter the evidence at the cut. The experiment checked the completed counts at every root.

Compare X and R, which expose the same interior actions. Use the highest final Q over all visited actions on each tree, then restrict it to the two first-cut survivors, then use the actual recommendation. Each column below gives a mean gain and paired SE on the slippery cliff. The three contributions add to X − R up to rounding. Both label series agree.

| Blocks | J of R | J of X | All Q | Survivor Filter | Final Play | X − R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 221--228 | −29.009129 | −28.465651 | +0.10544 ± 0.10544 | +0.43804 ± 0.33847 | 0 | +0.54348 ± 0.29508 |
| 229--236 | −28.695036 | −28.486871 | +0.10767 ± 0.10709 | +0.10049 ± 0.06093 | 0 | +0.20817 ± 0.16424 |

All 12 switches on the slippery cliff changed a horizontal command to up. The exception to the 11 highest-Q cases was key 0 in block 230. The unrestricted Q winner itself changed from left to up. In block 228 the unrestricted gain of 0.84348 disappeared after the cut. In block 233 the cut canceled an unrestricted loss of 0.07347. Comparing frozen readouts leaves the allocations intact. Allowing those eliminated actions to receive extra visits could also change their Q.

In X, both finalists represented one physical command at 992 of 4,032 roots for right and 160 for the rotating series. On the dry cliff the physical move changed at 16 roots with no change in J. The task suite and single visit budget cannot establish that adding a slot generally helps.

## Two Small Counterexamples

The [regression tests](../../../../crates/bench/compare/options/commitment/tests.rs) use known transition tables, uniform priors, and zero root noise. Action 0 is optimal. Action 3 always pays −2. A fifth slot, when present, copies action 3. Each test checks both the recommendation and the visit count of action 0.

**Exact chance predictions can temporarily get worse.** Action 0 pays zero. The other contenders pay +1 with probability 3/4 or 5/8 and otherwise pay −4 or −3 respectively. The first visit sees exact values −1/4 and −1/2. On the second visit the [chance allocator](../../../../src/search/_chance.rs) examines the more probable outcome of each action. The two means rise to +3/8 and +1/4. By the fourth visit both outcomes have been seen and their full probabilities restore the exact values.

| Budget | Visits Each before the Cut | Final Visits to Action 0 | Expected Reward of the Four-Slot Recommendation |
| ---: | ---: | ---: | ---: |
| 10 | 1 | 4 | 0 |
| 16 | 2 | 2 | −1/4 |
| 32 | 4 | 12 | 0 |

At 16 visits the losing gamble beats the other finalist even after its own estimate recovers. Adding the fifth slot moves elimination back to the first visit and restores action 0. [Centering chance rewards](../../../../src/rl/planning/finite.rs) also restores it with the original four slots.

**An earlier cut can hide a delayed reward.** In a deterministic model action 0 leads to a forced +3 with zero initial estimate. Its rivals pay 1 and 0.9 immediately. At 16 visits the four-slot search sees the second step and returns action 0. The five-slot search eliminates it after a single visit and settles for 1. At 32 visits the five-slot search recovers +3. These examples isolate opposite effects of the same change in timing.

## Preserving Explicit Equivalence

The [Rust test](../../../../crates/bench/compare/options/commitment/aliases.rs) marks one known extra ID and checks its complete outcome law against the declared command. It first assigns a total prior to each physical command and splits that mass across duplicate IDs for S. To recover C it adds those shares to one legal representative per class, normalizes each live row and leaves the other slots at zero. [Mdp::mixture_union](../../../../src/rl/mdp/_policy/_union.rs) retains the positive support throughout the model. [FiniteModel::with_policy](../../../../src/rl/planning/finite.rs) gives the search the projected priors.

C reproduced P's full action reports, recommendations and model counts in all 8,064 paired root checks. This restores the original search including its mistakes. The control needs a valid equivalence declaration at each state. Matching a first command or an estimated value does not supply one. For sampled proposals repeated occurrences may carry intentional probability mass.

## Reproduction and Costs

The AArch64 run used one CPU core and Rust 1.100.1 with the required workspace packages. The original option smoke and both original panels also reproduced their earlier CSVs byte for byte. A separate block 239 checked this study on two tasks. An initial smoke rejected unnormalized input to `mixture_union`. Normalizing its rows fixed the check before either main panel ran.

The 160 fits used 33,109,045 primitive steps. Each fit shares P across both series and runs W, S, X, R, and C separately for each. This gives 44,352 initial rows, 709,632 visits and 689,340 recurrent rows. The figures exclude source discovery, scoring, and smoke tests. The repeated P columns in the two records per fit describe the same work. C's counts equal P's by assertion. Each `cut` character is a base-32 bit mask of the surviving slots. The policy strings use labels 0 through 3 for left, down, right and up, 4 for the explicit copy and `x` for absent keys.

The [independent check](../../../../crates/bench/compare/options/commitment/slots.py) replays all 4,800 archived policies from primitive dynamics, validates the masks, and regenerates every summary row. Maximum absolute error in J was 3.24e−13.

```sh
study=crates/bench/compare/options/commitment
archive=docs/performance/generalization/option-aliases
cargo test --locked -p arbolearn --example options observed::commitment::tests
python3 -BS "$study/test_commitment.py"
python3 -BS "$study/slots.py" "$archive"
```

Rebuild the tables from the project root.

```sh
set -eu
reports=target/option-aliases
mkdir -p "$reports"
for part in smoke first second; do
  cargo test --release --locked -p arbolearn --example options "observed::commitment::aliases::$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$reports/$part.log"
  grep '^source,16,194,3036$' "$reports/$part.log"
  grep -E '^(task,block|dry-|slippery-)' "$reports/$part.log" > "$reports/$part.csv"
done
python3 -BS crates/bench/compare/options/commitment/slots.py "$reports" --write
for part in first second summary; do
  cmp "$reports/$part.csv" "docs/performance/generalization/option-aliases/$part.csv"
done
```
