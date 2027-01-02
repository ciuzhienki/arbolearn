# When Should the Transferred Skill Give Back Control?

Accounting for future skill decisions improved the selected return on 49 of 80 held-out cases and left 31 unchanged relative to the fixed-horizon control. Both methods still accepted two harmful proposals. Neither the [remaining-time experiment](protocol.md) nor the [continuation experiment](continuation-protocol.md) passed its deployment check. Both remain opt-in comparisons.

## Score the Complete Policy

The [replay](../../../../crates/bench/measurements/index.md#general-transfer-countdown) and [held-out cases](../../../../crates/bench/measurements/index.md#general-transfer-countdown) each cover ten targets on eight seed blocks. Both arms saw the same primitive transitions, source skill, and paired validation starts. Every known legal pair had support. The replay control matched the decisions and counts in the [earlier estimate](../../../../crates/bench/measurements/index.md#general-skill-transfer) on all 80 cases. The largest numerical difference was below 5.69e-14. The original scores remain available.

In the CSV files, `fixed` evaluates each command at a fresh horizon of 64. The `clock` arm rechecks that command at every arrival using the actual number of primitive steps remaining. Both methods assume uniform continuation when valuing the command. The `observed_delta` column measures the proposal before selection. The `selected_delta` column measures the winner among uniform play, the source, and that proposal. Both gains use exact target dynamics after the choice is frozen.

The example counts steps below the option wrapper. When a command is disabled, it presents a key outside the skill's policy and goals while preserving every primitive slot. This works for one skill and a uniform fallback. A state-dependent fallback would need the original observation, and multiple skills would need independent admission decisions.

| Panel | Method | Selected Gains | Ties | Losses |
| --- | --- | ---: | ---: | ---: |
| 29--36 | Fixed | 72 | 4 | 4 |
| 29--36 | Clock | 72 | 5 | 3 |
| 85--92 | Fixed | 72 | 6 | 2 |
| 85--92 | Clock | 72 | 6 | 2 |

Only three targets changed mean selected gain on the held-out panel. The final column uses the eight paired differences within each task.

| Target | Fixed | Clock | Change | Standard Error |
| --- | ---: | ---: | ---: | ---: |
| Dry near | 0.06334028 | 0.06325429 | −0.00008599 | 0 |
| Slippery near | 0.05784806 | 0.05778581 | −0.00006225 | 0.00000214 |
| Slippery cliff | −0.03230762 | −0.03201391 | +0.00029371 | 0.00957238 |

On the slippery cliff at seed 8700000, the clock raised the proposal's exact gain from −0.16401 to −0.05769. The paired validation mean rose from −0.26418 to +0.53323 and the selector accepted a harmful proposal. Both methods lost at seed 8800000. At seed 9100000, the clock prevented a loss of 0.03065. The new loss and both near-corridor declines violated the original criteria.

## Separate Time from the Continuation Policy

On the slippery cliff a frozen command at column nine has a positive full-horizon advantage. Repeating that command at every opportunity loses 0.005171 in expectation. Rechecking it with the true remaining-horizon advantage yields a gain of 0.001898. This diagnostic isolates the timing error using known dynamics. Training uses only the interaction log.

The deterministic near-hole corridor shows another failure mode. Its first row is `SFHFFFFFFFFG`. At the starting key, moving right passes the uniform test only with 13 through 28 steps remaining. Suppressing that one command restores the fixed controller's entire score. With 24 steps left, moving right gains 0.00001528 if all later actions are uniform. When the fixed skill can take over beyond the hole, the same decision loses 0.00404789. Exact dynamics and a correct episode clock still leave a mismatch between the assumed and deployed continuation policies.

Run `cargo test --release --example options -- countdown` for the [execution tests](../../../../examples/options/observed/countdown.rs) and [exact diagnostics](../../../../examples/options/observed/oracle.rs). Run `cargo test --release --example options -- countdown_reproduces_the_archived_decisions --ignored` to refit the archived comparisons.

## Search over Future Skill Decisions

The third arm builds a [two-choice model](../../../../examples/options/observed/countdown.rs) from the training log. Each physical state has an idle and a running copy. `Mdp::policy_model` turns one uniform primitive draw into a chance branch that always returns to idle. The other branch follows the source command and moves to running. At the skill's last command only the running copy may use it. Both alternatives consume one primitive step.

`Mdp::countdown` with `Rule::Argmax` solves this restricted problem from the deadline back to the start. Uniform play wins exact ties. The learned command has the same outcomes whether it starts or continues an option, so one decision per key and remaining horizon suffices. The source still enforces eligibility. The new policy can reproduce both earlier policies in its model. Maximizing there can also favor inaccurate estimates.

The [three-arm replay](../../../../crates/bench/measurements/index.md#general-transfer-countdown) on blocks 85 to 92 reproduced all 160 control rows byte for byte. The new rule selected 72 gains, seven ties, and one loss. Before selection its mean proposal on the slippery cliff fell from −0.21551 under the fixed control to −0.22854. One improvement in selection gives little evidence that the proposals themselves are safe.

On [blocks 93 to 100](../../../../crates/bench/measurements/index.md#general-transfer-countdown), all three methods selected 73 gains, five ties, and two losses. The selected labels agreed on every case, but the behavior of an `observed` winner depended on its fitted controller. Relative to the clock, the continuation rule improved 48 cases and tied 32. The table reports mean selected gains over uniform play across the eight fits for each changed target. Open corridors and the dry cliff were unchanged.

| Target | Fixed | Clock | Continuation | Paired SE vs Fixed |
| --- | ---: | ---: | ---: | ---: |
| Dry near | 0.06334028 | 0.06325429 | 0.06335032 | 0 |
| Dry middle | 0.04129295 | 0.04129295 | 0.05175637 | 0 |
| Dry far | 0.02449595 | 0.02449595 | 0.03094412 | 0 |
| Slippery near | 0.05784806 | 0.05778113 | 0.05785649 | 3.23e-8 |
| Slippery middle | 0.03944312 | 0.03944312 | 0.04750608 | 1.03e-7 |
| Slippery far | 0.02389001 | 0.02389001 | 0.02893722 | 8.81e-8 |
| Slippery cliff | −0.00902419 | −0.00870055 | −0.00870055 | 0.00032364 |

The deterministic near-hole test recovered the original gain. The number of wins and losses did not improve. On the slippery cliff at seed 9600000 all three paired means were +0.91055 with standard error 0.56263 against a true gain of −0.00517. At seed 9500000 the mean was +0.03874 with standard error 0.29467 against a true gain of +0.00478. Subtracting one standard error would preserve the first mistake and discard the second gain.

In one [cost diagnostic](../../../../crates/bench/measurements/index.md#general-transfer-countdown) on an AArch64 CPU, collecting 16,548,410 steps and fitting the shared model took 6.619 seconds. The fixed, clock, and continuation proposals took 23.71, 36.40, and 20.76 **milliseconds** in total. Their respective case P50/P95 times in microseconds were 309/535, 480/732 and 282/463. The continuation proposal took less time in all 80 comparisons against either control. Saving about three milliseconds relative to fixed has little effect on the full collection and fit time. This single run excludes validation and scoring.

## Cost of Collecting First Visits

The [32 paired measurements](../../../../crates/bench/measurements/index.md#general-transfer-countdown) compare each change with the original implementation on [HW1](../../../../crates/bench/measurements/hardware.md) on 27 December 2026 UTC. Both comparisons use release binaries and alternate process order over eight rounds per estimator. The control stores every first-visit return and builds a set of visited keys per episode. In run 91 the candidate uses one [streaming branch accumulator](../../../../src/root/_samples/stream.rs) per legal action. In run 93 it also records the last episode in each key's menu, removing the extra set and its lookups.

Run `--estimate-mc --timing` and `--estimate-model --timing` as described in the [collection benchmark](../../../design/details/skill-transfer.md#measure-the-cost). Each process fits 80 cases covering 16,562,436 primitive steps. Sum all 80 `fit_ns` values within a process, then take the median of those eight totals. Divide the step count by that median for throughput. The P50 and P95 columns use the 40th and 76th sorted case times within each process, followed by the median over rounds. Each cell shows the paired control first.

| Run | Estimator | Total in Seconds | Million Steps per Second | Case P50 in Milliseconds | Case P95 in Milliseconds | Peak RSS in KiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 91 | First visits | 4.375 → 4.526 | 3.785 → 3.659 | 64.47 → 65.96 | 74.02 → 77.58 | 5498 → 3212 |
| 91 | Fitted model | 6.814 → 6.915 | 2.431 → 2.395 | 93.79 → 95.60 | 138.35 → 139.71 | 4626 → 3340 |
| 93 | First visits | 4.375 → 4.161 | 3.786 → 3.981 | 64.53 → 60.47 | 73.94 → 71.01 | 3852 → 3340 |
| 93 | Fitted model | 6.818 → 6.605 | 2.429 → 2.507 | 93.84 → 90.62 | 138.46 → 134.39 | 3980 → 3468 |

Streaming alone increased total fit time in every pair. With the episode marker the total fell in eight of eight first-visit pairs and seven of eight model pairs. Median totals fell by 4.9% and 3.1% respectively. Whole-process peak RSS includes startup and source discovery. It varied substantially even for the same control binary, so compare RSS only within each run. In run 93 both estimator medians fell by 512 KiB.

The two estimator reports and both attribution reports matched their same-run controls byte for byte. All paired timing rows matched on the task, seed, training steps, modeled outcomes, missing actions and starts. The older published files remain unchanged.
