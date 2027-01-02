# Remaining time and transferred skills

This protocol is fixed before implementing the comparison. Its question is whether a controller should reconsider a learned primitive command as the **episode** runs out of steps. The [earlier study](../../../design/details/skill-transfer.md) used a fresh horizon of 64 at every visit. A command on the slippery cliff at column 9 can have positive full-horizon advantage and a negative total effect from late visits.

## Intervention

Keep the existing one-skill source, legal actions, starts, goals, discount 0.97, primitive horizon 64 and uniform fallback. Both methods use the same 4,096 logged uniform episodes and the same fitted transition counts. For every legal source command, evaluate its action value under uniform continuation and subtract the uniform state value. Use the existing full-horizon estimator as the fixed control.

The countdown candidate uses the same calculation at each remaining horizon from one to 64, with zero continuation at the deadline. Admit a command only for **strictly positive** estimated advantage. Check both initiation and continuation. A refusal during execution returns control before consuming another primitive. Decrement the horizon on every physical step, including fallback steps and steps within a skill. Starting another option leaves the episode clock unchanged. A key with no command stays unavailable. If any known legal pair lacks evidence, both arms use the unchanged first-visit fallback for the entire task.

Neither method gets a tuned threshold, extra trajectories, a reset at a chosen state or access to target dynamics. The comparison changes the execution rule. It does not change the training policy or the set of source commands.

## Samples and selection

Multiply each block by 100,000 to get its first training seed. Replay blocks **29–36** against the [archived control](../../../../crates/bench/measurements/index.md#general-skill-transfer). Reserve previously unused transfer blocks **85–92** for the held-out comparison. Each panel has 80 cases. Cross dry and slippery dynamics with the open, near, middle and far corridor layouts and the cliff. Cases in one block can be correlated.

Use the existing 256 paired validation seeds starting 10,000 after the first training seed. Compare uniform play, the original source and **one** proposal per arm using paired mean return. Ties favor uniform, then source. Reuse the baseline and source observations across arms. The two proposals never compete in the same selection. Freeze both decisions before constructing the target scoring model.

Score by exact finite-horizon expectation. For a skill, carry a running bit as well as physical state. A fallback action resets that bit even if it matches the skill's primitive. Validate the countdown scorer with always-open and always-closed controls, and separately inspect the known column-9 reversal using true dynamics in a diagnostic test only.

## Decision rule

Report the exact discounted gain relative to uniform, both before and after selection. Classify gains and losses outside `±1e-10 * (1 + abs(uniform))`, treating the rest as numerical ties. This tolerance is for reporting only. Report new and avoided selected losses, lost positive selections, and the paired change in mean selected gain per target. Do not pool return magnitudes across reward scales.

Keep the method experimental unless **all** conditions hold on blocks 85–92.

- No new selected loss and no previously positive selection reduced to a tie or loss.
- Fewer selected losses, or more positive selections, over the full panel.
- No target's mean paired change below minus two standard errors beyond numerical tolerance. Compute each standard error as the sample standard deviation of its eight paired changes divided by the square root of eight. This is a descriptive screen with few blocks.

Retain all cases, including failures. A better local proposal alone is insufficient for promotion. The protocol tests the timing error. Model estimation error and whole-policy selection noise can still produce harmful choices.

## Reproduction

Use the same release binary and machine for both panels. Run the control replay before opening the held-out panel.

```sh
cargo test --release --example options -- countdown
cargo build --release --example options
bin=target/release/examples/options
"$bin" --estimate-clock > replay.csv
"$bin" --estimate-clock-held > held.csv
```

For a cost diagnostic, append `--timing` to the replay invocation. Measure shared interaction and fitting separately from constructing either proposal. Alternate which proposal runs first between blocks. Exclude validation and exact scoring from these times. Keep the timing data separate from deterministic scores.
