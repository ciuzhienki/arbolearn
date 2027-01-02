# Reduce Noise in Skill Validation

Accounting for future skill starts removed almost all variation in paired estimates on the five deterministic tasks. Across 80 fits the largest absolute error was 1.14e-13 and the largest paired standard error was 7.48e-14. The fixed continuation covered both the source skill and its refined proposal.

On the fresh stochastic tasks, it reduced standard error in 128 of 151 eligible cases and increased it in 23. One proposal was empty and 64 cases lacked coverage. The ratios below compare estimates of the proposal before selection. Gains, ties, and losses cover all 216 stochastic decisions after selection by mean.

| Validation Estimate | Median Standard Error Ratio | Median Task Error Ratio | Gains | Ties | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1 | 1 | 149 | 58 | 9 |
| Shared continuation | 0.967 | 0.971 | 147 | 60 | 9 |
| Fixed policy | 0.954 | 0.904 | 147 | 60 | 9 |

The fixed correction avoided one loss, introduced one, and discarded three gains. At seed 8200000 on the uppermost cliff row, the standard error fell from 0.19255 to 0.15533. The mean changed from −0.02307 to +0.01432 against a true gain of −0.02261. Both corrections failed the deployment check. We kept them outside the default selector.

All three methods agreed on 247 of the 256 fresh decisions, including eight losses. At seed 7700000 on the slippery cliff they estimated +2.109, +1.356, and +1.295 for a true gain of −0.829. A convex combination of the three complete score vectors cannot reverse a unanimous winner under the same tie order. Further gains here require different evidence or a different selection rule.

## Center the Random Fallback

The [transfer study](../../../design/details/skill-transfer.md) fits the same skill from 4,096 episodes and validates it against uniform play on 256 new starts. Fix the skill, model, and action menu before validation. When the controller executes a uniform primitive action $a$ at state $s$ with $h$ primitive steps left, subtract this term from the validation return.

$$
d_t \left(\widehat Q_h(s,a) -
  \frac{1}{|A|} \sum_{b \in A} \widehat Q_h(s,b)\right)
$$

$A$ is the current primitive menu. $d_t$ multiplies the task and learner discounts before this draw. The fixed skill ID and current menu determine eligibility independently of the sampled action. A skill invocation contributes no correction. Count the last fallback action even if it ends the episode. Stop after the actual terminal or 64 primitive steps.

Under independent uniform draws the term has conditional mean zero at every active fallback. All four actions are legal in these tasks, so one random word suffices per primitive. The dynamics use a separate stream. Apply the correction to **both** paired returns. The difference still estimates the gain of the frozen policy even if the model is inaccurate. This argument does not extend to the winner after selection.

We compared three estimates on the same transitions. The control uses raw discounted return. The shared correction takes uniform continuation from the fitted model. The fixed correction includes future skill invocations in its continuation. Each state has one idle copy and one running copy. The policy either prescribes one command or draws uniformly. Restricting the model to the supported actions makes a uniform countdown exact for this policy on this model. For deterministic dynamics known exactly, every corrected step gives the current value minus discounted successor value. These differences telescope to the start value.

Unknown legal transitions disable the correction for the entire fit. In validation an unsupported menu disables the entire step. The true model scores the policies only after all recommendations are final. No training row or actual reward changes.

## Check Fresh Starts

Multiply the block number by 100000 to recover its first training seed. Blocks 29 to 60 used the original ten targets. Blocks 61 to 68 used 27 stochastic targets from the transfer study. Each subsequent block also included the five deterministic tasks. Blocks 69 to 76 tested the shared estimate. We repeated these 256 cases with all three methods and tested the fixed estimate on blocks 77 to 84. Targets in one block share seeds. Different skill placements can use the same training trajectories.

The [summary](../../../../crates/bench/measurements/samples.md) (`summary.csv`) reports paired standard errors for the proposed skill before selection. Divide each adjusted error by its raw counterpart and take the median. For mean absolute error, first average the absolute deviations from exact gain within a task, then compare these averages by their median ratio. Both metrics exclude cases without support, empty proposals, and zero raw standard errors. Policy outcomes include every case, counting absolute gains within 1e-11 as ties.

The [exceptions](../../../../crates/bench/measurements/index.md#general-transfer-noise) record every negative proposal gain, selected loss, or changed winner under the mean, lower, or split rule. Read `observed` as the pooled proposal. Read `NA` as an arm outside the panel. Each label maps to the corresponding exact gain over uniform play. The summary counts unanimous winners and their losses across all methods available in a block. The deployment check rules out any new or larger loss and any previously positive gain that falls to zero or below.

## Reproduce the Comparisons

Use a disposable source copy. The first experiment adds two estimates to the example. The subsequent patch adds the fixed continuation and changes the seed range. The [audit](study.py) checks 80 archived controls, recovers selections from validation statistics, and compares the two repeated arms field by field.

```sh
study=docs/performance/generalization/noise-study
out=$(mktemp -d)
git apply "$study/layouts.md" "$study/uniform.md"
cargo test --release --example options -- variance_
cargo run --release -q --example options -- --variance > "$out/uniform.csv"
git apply "$study/fixed.md"
cargo test --release --example options -- variance_
cargo run --release -q --example options -- --variance > "$out/fixed.csv"
python3 -B "$study/study.py" "$out/uniform.csv" "$out/fixed.csv" "$out"
diff "$study/summary.csv" "$out/summary.csv"
diff "$study/exceptions.csv" "$out/exceptions.csv"
```
