# A Learned Option in a Primitive MCTS Policy

**Committing to the option changed discounted return in one of 160 fits.** It reduced the expected number of decisions in 81. The other changes in return happened earlier, while adding a menu slot or predicting several steps together. On the slippery cliff, duplicating a primitive explained all nine improvements over primitive search. No slippery cliff policy with the duplicate ever selected that slot.

The [protocol](protocol.md) was fixed before collection. The [source](../../../../examples/common/transfer.rs) learned one skill on a corridor from 16 search episodes. Each of ten familiar targets had eight new fit seeds per panel. Each fit supplied a separate empirical model from 4,096 uniform episodes. Every search used this learned model, 16 visits per root, and the same estimates. We froze the complete stationary policy before constructing the exact scoring model. Each physical episode ends after at most 64 steps. Discounted return J uses 0.97 per primitive.

| Policy | Search Menu | Execution |
| --- | --- | --- |
| P | Primitives | Take the chosen primitive |
| X | Append an exact copy of the skill's first primitive wherever initiation is legal | Take one primitive |
| F | Replace the duplicate with a prediction of the whole skill | Take only the first primitive and consult the policy again |
| A | Reuse F's trees and recommendations | Continue a selected skill until it stops or time runs out |

F is a counterfactual that deliberately disagrees with the prediction used in its search. The differences telescope in this order. They do not estimate effects in every possible order.

## Paired Differences

Cells count improvements, ties, and losses in J. The [first](../../../../crates/bench/measurements/index.md#general-option-commitment) and [second](../../../../crates/bench/measurements/index.md#general-option-commitment) panels keep every fit. The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) gives absolute means, paired standard errors, worst cases, and work counts by task. The ten tasks in a block share seeds. Counts describe these cases only.

| Change | Blocks 201--208 | Blocks 209--216 |
| --- | ---: | ---: |
| X − P, duplicate slot | 4 / 76 / 0 | 5 / 75 / 0 |
| F − X, prediction | 8 / 71 / 1 | 8 / 72 / 0 |
| A − F, commitment | 1 / 79 / 0 | 0 / 80 / 0 |
| A − P, total | 12 / 67 / 1 | 13 / 67 / 0 |

All 128 lake fits tied at every stage. In the dry open corridor A needed one decision to travel 11 steps. F needed 11. Both earned 0.737424.

On the dry cliff P and X walked up to the top boundary and stayed there until timeout. F and A reached the goal in 13 steps in all 16 fits. J rose from −28.587967 to −10.899097. The multi-step prediction supplied the whole gain. Following the option reduced the decision count from 13 to three.

On the slippery cliff the mean A − P was +4.422721 with paired SE 3.981646 in the first panel and +3.120909 with SE 2.541402 in the second. Two blocks dominate those means. In blocks 201 and 214, X changed only key 1 from left to up. Left can slip down onto the cliff there. Up cannot. J rose by 32.214767 and 20.559113.

**Block 205 on the slippery cliff lost 0.194191.** P and X scored −28.935642. At key 9 the full prediction replaced up with the skill, which starts right. That command has a one-third probability of falling immediately. F dropped to −29.153392. At key 10, continuation allows right even though starting a new skill is illegal there. F would choose down. Commitment recovered 0.023559 and A finished at −29.129833.

## Why a Duplicate Can Matter

Uniform slot weights raise the total prior for right from 1/4 to 2/5 at legal starts. Each copy has separate visit counts. The [halving schedule](../../../../src/alloc/_halving.rs) also changes. With four candidates, each gets two visits before the cut and both finalists reach six. With five, each gets one visit before the cut and the finalists finish with seven and six. The [recommendation](../../../../src/search/_root/_play.rs) first compares completed visits.

The [duplicate action follow-up](../option-aliases/) varies class weight independently of the extra slot and checks which moves survived the first cut.

For a stochastic branch the first prediction from [FiniteModel](../../../../src/rl/planning/finite.rs) is the model expectation at the chance node. Further visits explore individual outcomes. Changing the cut can change which evidence survives. X changes prior mass, allocation and menu width together, including inside the tree. This experiment cannot isolate their individual effects. A full option may share its first command with a primitive while predicting a different distribution of rewards, discounts, and endpoints. Treating both as duplicates would discard that distinction.

## Checks and Accounting

The source fit used 194 initial and 3,036 recurrent rows. Both panel runs and a separate smoke run reproduced this fit. Across the main panels the collector took 33,095,278 primitive steps. Composing [option predictions](../../../../crates/bench/compare/options/commitment/model.rs) used 888,452 branch updates. Two bootstrap checks against primitive unrolling differed by at most 1.14e−13. P, X and F each searched 4,032 roots and used 62,654, 62,558 and 58,728 recurrent rows respectively. A reused F. All recommendations were cached. Fewer deployment decisions imply no measured speedup here.

The [Rust scorer](../../../../crates/bench/compare/options/commitment/score.rs) tracks the physical state and whether the skill is running. It also checks one independent execution stream per fit and policy against unwrapped primitive execution. The separate [Python check](../../../../crates/bench/compare/options/commitment/commitment.py) rebuilds both task dynamics and recomputes the exact returns, clocks and slot counts from the archived policies. Maximum absolute disagreement was 4.69e−13. Labels 0 through 3 mean left, down, right, and up. Label 4 starts the skill. An `x` marks a key without a decision. The skill moves right through key 10 and can start at keys 0 through 9 when legal.

## Reproduce

Run from the project root. The [experiment](../../../../crates/bench/compare/options/commitment/mod.rs) is a private test module of the options example. The reference run used Rust 1.100.1 in release mode with only the required workspace packages. Python 3.10 or newer suffices for the optional independent check.

```sh
study=crates/bench/compare/options/commitment
archive=docs/performance/generalization/option-commitment
python3 -BS "$study/test_commitment.py"
python3 -BS "$study/commitment.py" "$archive"
```

Rebuild both panels without writing into the archive. The smoke block 219 stays separate.

```sh
set -eu
reports=target/option-commitment
mkdir -p "$reports"
cargo test --release --locked -p arbolearn --example options observed::commitment::tests -- --test-threads=1
for part in smoke first second; do
  cargo test --release --locked -p arbolearn --example options "observed::commitment::$part" \
    -- --ignored --exact --nocapture --test-threads=1 > "$reports/$part.log"
  grep '^source,16,194,3036$' "$reports/$part.log"
  grep -E '^(task,block|dry-|slippery-)' "$reports/$part.log" > "$reports/$part.csv"
done
python3 -BS crates/bench/compare/options/commitment/commitment.py "$reports" --write
for part in first second summary; do
  cmp "$reports/$part.csv" "docs/performance/generalization/option-commitment/$part.csv"
done
```
