# A Sampled Safety Check on Slippery Cliffs

Rejecting commands that had ever fallen on their first primitive step improved mean return in **759** comparisons and reduced it in **116**, with 149 ties. Across all 37,888 starting states, 4,213 had a lower expected return. The [deterministic result](../README.md#reusing-a-first-step) depended on the transition law.

## Equal Work

Both [panels](protocol.md) have 128 seeds. The [Rust search](../../../../../examples/generalization/metered.rs) uses 96 or 768 model calls at every state, with or without the transferred skill. Each visited command gets one first-step observation per completed simulation. Incomplete simulations consume calls and contribute no votes. All readouts share the same visits and simulation returns, ranked by visits, mean, and original position. If nothing remains after filtering, the readout keeps the ordinary recommendation.

**First** rejects a command if its first visit began with a fall. **Any** checks that first primitive step on every visit. **Oracle** excludes commands whose first primitive step has positive fall probability under the true transition law. The oracle has additional information. It can still miss a later step of a skill.

The [reviewer](review.py) recovers the ordinary choice from the archived visits and scores. It integrates each fixed policy over 64 primitive steps. A fall costs 100 and returns the agent to state 36. The goal is absorbing with zero subsequent reward. Intermediate states record whether the corridor skill is still active. A second calculation propagates probability mass forward for the first seed of each block and checks both reset and uniform starts. The [Rust test](../../../../../examples/generalization/metered.rs) checks how the skill releases control after leaving the demonstration row.

## Any versus the Ordinary Vote

The changes below average the 37 starting states within each seed. Error bars are paired standard errors over seeds. Each count combines both panels. The [full results](../../../../../crates/bench/measurements/samples.md) (`summary.tsv`) include all four readouts, reset outcomes, expected falls, goal probabilities and the number of commands with undiscovered risk.

| Menu | Calls | First Panel ± SE | Second Panel ± SE | Higher / Tied / Lower | Starts with Lower Return |
|---|---:|---:|---:|---:|---:|
| Primitive | 96 | +26.92 ± 17.60 | +17.30 ± 14.73 | 136 / 79 / 41 | 1,446 |
| With skill | 96 | +51.76 ± 18.61 | +51.68 ± 20.87 | 139 / 70 / 47 | 1,744 |
| Primitive | 768 | +384.64 ± 37.79 | +388.74 ± 37.96 | 244 / 0 / 12 | 405 |
| With skill | 768 | +408.03 ± 41.21 | +348.74 ± 35.98 | 240 / 0 / 16 | 618 |

At 768 calls, Any improved return on 484 of 512 comparisons. First improved it on 297 and lost on 100. At that cap the mean probability of reaching the goal from reset under Any remained below 0.03 in every block. A large reduction in fall penalties can coexist with a small chance of finishing.

With primitives alone the oracle avoided every fall. With the skill and 96 calls it found no eligible vote at 429 roots across the two panels. At 768 calls the oracle chose an immediately safe command at every state, yet the skill still led to 0.0381 and 0.0373 expected falls per episode, averaged over starts. From state 24, moving right is immediately safe. Reaching 25 and then falling within the same skill has probability 1/9.

## A Single Changed Command Can Trap the Agent

At seed 3277006 with primitives and 96 calls, the only difference between Full and Any was at reset. Each of the four commands had one visit. The right and down commands both averaged −222. Right came first in the vote and fell immediately. Down had no recorded fall. Any therefore chose down.

From reset, a down command slips right into the cliff, stays against the lower wall, or stays against the left wall. All three outcomes lead back to reset. The expected reward is (−100 − 1 − 1) / 3 = −34 per step. This takes the 64-step expected return from −612.05 to exactly −2,176. A [regression test](test_review.py) also checks the two-step skill risk and the fallback rule.

## Beyond the First Step

The [whole-command comparison](adaptive/README.md) replays all 116 return losses and charges every extra probe to the same online budget. Both uniform and adaptive probes removed the losses against ordinary UCT on this panel. The [transfer experiments](adaptive/shift/README.md) change the movement probabilities and recover failures that the first panel missed.

## Reproduce

The [archive](../../../../../crates/bench/measurements/index.md#general-transfer-slippery) has one CSV row per root. The first eight fields are `slip`, seed, state, skill flag, cap, completed visits, discarded calls, and ordinary command. Each subsequent group of five holds the command, visits, mean, first fall indicator and total first-step falls. The command IDs are left, down, right, up and the skill, in that order. Run from the repository root in Bash.

```sh
set -o pipefail
d=docs/performance/generalization/transfer-budget/slippery
python3 -BS "$d/review.py" | diff -u "$d/summary.tsv" -
python3 -BS "$d/test_review.py"
cargo test --release --locked --example generalization control::metered::slippery -- \
  --exact --ignored --nocapture --test-threads=1 |
  grep '^slip,' | cmp <(xz -dc "$d/votes.csv.xz") -
```
