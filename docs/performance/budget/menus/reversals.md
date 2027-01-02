# One Missing Outcome Can Reverse a Search

The three largest losses in the [discounted tail study](tail.md#when-both-continuations-fail) share two causes. The learned model missed a fall, making a dangerous move look almost as good as the safe one. Later visits then brought the average value of the safe move below that of its rival. Correcting the one faulty distribution prevented every reversal in these three cases.

These are retrospective diagnoses. We picked the cases after observing the losses. They give no estimate of the frequency or expected benefit of a fix on new tasks.

## What the Search Saw

In [slippery CliffWalking](../../../../crates/envs/src/grid.rs), action 3 at each of these states falls with probability one third. A fall pays −100 and sends the agent to state 36. The [model fit](../../../../examples/budget/tasks.rs) took 16 samples per action. None of the 16 samples for action 3 included a fall in any of the three cases. This happens with probability `(2/3)^16`, about 0.15%, for a single such row before selection. The independent verifier saw at least one fall in each case.

The original 128-visit plan considered actions 0 and 3. At 8 visits it chose 0. The first change to 3 came at visits 40, 34, and 36. Two cases changed back several times. At 128 visits both actions had 64 visits each and all three searches chose 3. Capping depth at the pilot frontier led to the same final actions.

| Stream and Offset | State | True Gap | Model Gap | Later Choices | Chance | Predictions | Q at 8 | Q at 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18, 70 | 26 | +33.04030 | +0.01009 | −0.66992 | −0.00039 | +0.00179 | +0.01663 | −0.65844 |
| 21, 100 | 27 | +33.06505 | +0.04426 | −0.48324 | −0.00065 | +0.00381 | +0.05406 | −0.43582 |
| 22, 70 | 29 | +33.15300 | +0.04434 | −0.24472 | −0.00062 | +0.05730 | +0.10121 | −0.14370 |

Each entry subtracts action 3 from action 0. The true and model gaps assume optimal continuation in the task and fitted model respectively. The last Q gap equals the model gap plus the three contributions from [the recorded tree](../../../../src/search/_outcome/_explain.rs), up to rounding. The missing fall belongs to the model gap. The chance column measures chance sampling **inside that model**. The contribution from decisions below the root is large enough to reverse the ordering in each fitted model.

## Change One Input

Each column gives the recommended action at 128 visits. Keep the same mask, critic and policy logits except for the named intervention.

| Search | 18, 70 | 21, 100 | 22, 70 |
| --- | ---: | ---: | ---: |
| Original | 3 | 3 | 3 |
| True dynamics | 0 | 0 | 0 |
| True optimal critic | 3 | 3 | 3 |
| Both | 0 | 0 | 0 |
| True dynamics only at the starting state and action 3 | 0 | 0 | 0 |
| True dynamics everywhere except that row | 3 | 3 | 3 |
| Policy tracking at the root | 3 | 3 | 0 |
| Uniform policy throughout | 0 | 3 | 0 |

The two row interventions apply on every return to that state. The repair preserved action 0 at **every checkpoint from 8 through 128**. The last two controls help some cases but miss others.

Two further checks reuse the original visits. Choosing the larger reported Q still selects 3 in all cases. Replacing all predictions by optimal values in the fitted model leaves gaps of −0.66023, −0.43963, and −0.20100. Taking the best visited continuation at each decision and averaging covered chance outcomes instead gives +0.01230, +0.04288, and +0.09514. This alternative changes how later decisions contribute. It can also amplify estimation errors, so these selected cases cannot justify changing the default backup.

## Reproduce

The [regression test](../../../../examples/budget/adaptation/depth/tail/contrast.rs) checks the lost outcome, the visit counts, the sign reversal and both single-row interventions. The second command exports both root edges at each visit from 8 to 128 for all eight searches. The `fixed` column replaces predictions on the original visits. The `greedy` column uses the best visited continuation.

```bash
cargo test --locked --release --example budget revisit_the_largest_tail_reversals
cargo test --locked --release --example budget trace_tail_reversals \
    -- --ignored --nocapture --test-threads=1 > target/reversals.log
sed -n 's/^.*\(reversal,.*\)/\1/p' target/reversals.log > target/reversals.csv
```
