# Repeating CliffWalking Training at Three Lengths

On the same NVIDIA A16, the second 1,024-update run reproduced all 12 Rust loss traces, final Q values, and network digests exactly. Under the same conditions **nine native JAX loss traces and all 12 JAX traces using matching optimizer controls differed across runs**. Each JAX mode lost one successful start. This variation within JAX limits what we can infer from a single comparison between implementations.

We wrote the [repeat protocol](protocol.md) after observing the [long replay](../README.md). The [collector](collect.py) launches fresh processes for all 12 combinations of estimator and seed. It first repeats 1,024 updates, then runs 896 and 960 independently from the same initialization. Each length uses Rust, JAX with native powers, and JAX with the Rust optimizer controls. The two JAX modes appear as Native and Controls. Each estimator uses seeds 8501 through 8506.

## Repeat at 1,024 Updates

For each input, the [worker driver](../run.py) makes two requests to a training process.

- `train` starts from the initial model and returns every loss and the final legal Q values.
- `verify` starts a separate fit in that same process and returns both final parameter vectors. The collector stores SHA-256 digests of their little-endian f32 bits.

The original and repeat runs use separate processes. We compare corresponding requests between runs. Even complete agreement cannot establish that the separate export reproduced the parameters of the fit that produced the loss trace.

Each numerical cell below counts seeds out of six with a difference between runs. Losses and Q compare every f32 bit, including the sign of zero. Online and Target compare the two parameter digests separately. Policy checks greedy actions in all 37 live states. Goal compares success from state 36.

| Method | Worker | Losses | Q | Online | Target | Policy | Goal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | Rust | 0 | 0 | 0 | 0 | 0 | 0 |
| DQN | Native | 5 | 5 | 5 | 5 | 5 | 0 |
| DQN | Controls | 6 | 6 | 6 | 6 | 6 | 0 |
| Double DQN | Rust | 0 | 0 | 0 | 0 | 0 | 0 |
| Double DQN | Native | 4 | 4 | 4 | 4 | 3 | 1 |
| Double DQN | Controls | 6 | 6 | 6 | 6 | 6 | 1 |

The next table pools the 12 cases for each worker. First Bit and First Outside are the earliest positions with any bit difference and with a difference outside tolerance. Positions start at one. The loss index denotes a training step. The Q index denotes an entry in the final predictions, flattened by state and legal action order. Outside counts individual absolute gaps above `5e-6 + 5e-5 * abs(original)`. Maximum is the largest absolute gap.

| Worker | Measure | First Bit | First Outside | Outside | Total | Maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rust | Losses | none | none | 0 | 12288 | 0 |
| Rust | Q | none | none | 0 | 1776 | 0 |
| Native | Losses | 9 | 162 | 5496 | 12288 | 0.24523 |
| Native | Q | 1 | 1 | 1313 | 1776 | 2.8216 |
| Controls | Losses | 7 | 203 | 7446 | 12288 | 0.38749 |
| Controls | Q | 1 | 1 | 1770 | 1776 | 3.0136 |

Across all 12 cases, the earliest loss difference occurred at step 9 for Native and step 7 for Controls. All losses in the first 64 steps stayed within tolerance. Later, substantial differences appeared in both loss traces and final Q values. Native Double DQN on seed 8503 and Controls Double DQN on seed 8502 each went from reaching the goal in 15 moves to entering a loop. The success counts out of 12 went from 3 to 3 for Rust, 4 to 3 for Native, and 3 to 2 for Controls.

The same binary and script digests, replay, initial weights, and device model do not guarantee identical results across processes. These observations cannot identify the source of the variation or establish that any backend always behaves this way.

## Earlier Fits

The [reviewer](review.py) checks the executable, controller, device, initial weights, legal order, and digest of the first 64 replay batches against the original run. At 1,024 updates it also checks the full replay digest. All 36 initial Rust inference requests matched the original untrained predictions bit for bit. The shorter fits use the same sampling code and seeds. The archives lack separate input digests for the 896 and 960 prefixes of the full run.

We compare each shorter loss trace with the corresponding prefix of each 1,024-step trace in the **same** implementation. Counts pool both estimators, giving 12 trials per row. Changed counts trials with any f32 bit difference. First gives the earliest such step across trials, starting at one. Outside counts individual losses where the absolute gap exceeds `5e-6 + 5e-5 * abs(longer loss)`. Maximum gives the largest absolute gap.

| Worker | Length | Against | Changed | First | Outside | Maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Rust | 896 | Original | 0 | none | 0 | 0 |
| Rust | 896 | Repeat | 0 | none | 0 | 0 |
| Rust | 960 | Original | 0 | none | 0 | 0 |
| Rust | 960 | Repeat | 0 | none | 0 | 0 |
| Native | 896 | Original | 12 | 4 | 5404 | 0.26966 |
| Native | 896 | Repeat | 10 | 4 | 5626 | 0.26966 |
| Native | 960 | Original | 11 | 9 | 5573 | 0.27418 |
| Native | 960 | Repeat | 10 | 17 | 5057 | 0.26966 |
| Controls | 896 | Original | 10 | 7 | 4113 | 0.31267 |
| Controls | 896 | Repeat | 10 | 22 | 5093 | 0.30106 |
| Controls | 960 | Original | 11 | 7 | 5700 | 0.21216 |
| Controls | 960 | Repeat | 11 | 8 | 6021 | 0.38748 |

Both shorter traces matched the repeat at every shared loss in all 12 Rust cases. Neither native JAX estimator had a case where **both** shorter traces matched the repeat. With Controls, only DQN seed 8506 did. The JAX results below describe separate fits. Treating the three lengths as snapshots from one trajectory would confound training progress with variation between runs.

A loss is measured before its update. Even an identical prefix cannot prove identical final parameters after the last update. There are no intermediate parameter snapshots from the long fits.

## Policy Changes

The numbered columns count starts reaching the goal at each length. For the 1,024 column we use the fresh repeat. The last four columns count seeds with any change across these three lengths. A seed counts once in a column even if it changes twice. Goal checks success, Path checks the sequence of visited states and outcome, First Action checks the decision in state 36, and Policy checks every legal decision. Each row uses six paired seeds.

| Method | Worker | 896 | 960 | 1024 | Goal | Path | First Action | Policy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DQN | Rust | 0 | 1 | 1 | 2 | 6 | 3 | 6 |
| DQN | Native | 1 | 3 | 1 | 4 | 6 | 3 | 6 |
| DQN | Controls | 2 | 1 | 1 | 4 | 6 | 3 | 6 |
| Double DQN | Rust | 1 | 1 | 2 | 3 | 6 | 3 | 6 |
| Double DQN | Native | 0 | 1 | 2 | 3 | 6 | 5 | 6 |
| Double DQN | Controls | 2 | 2 | 1 | 4 | 6 | 3 | 6 |

Each cell below follows **896 / 960 / 1,024**. A number counts moves to reach the goal. A loop repeats a state without reaching the goal. A fall resets the agent to state 36 with a penalty. The [environment](../../../../../envs/src/grid.rs) is deterministic, so a stationary greedy policy cannot escape a repeated state. The reviewer independently traces the outcomes and checks the 256-decision returns from the start and across all live states.

| Method | Seed | Rust | Native | Controls |
| --- | --- | ---: | ---: | ---: |
| DQN | 8501 | loop / loop / loop | loop / 15 / loop | loop / loop / loop |
| DQN | 8502 | loop / loop / loop | loop / 15 / loop | 13 / loop / loop |
| DQN | 8503 | loop / loop / 15 | loop / loop / loop | loop / loop / 15 |
| DQN | 8504 | loop / 13 / loop | loop / loop / loop | loop / 13 / loop |
| DQN | 8505 | loop / loop / loop | 13 / 13 / loop | loop / loop / loop |
| DQN | 8506 | loop / loop / loop | loop / loop / 17 | 17 / loop / loop |
| Double DQN | 8501 | loop / loop / loop | loop / loop / loop | loop / 15 / loop |
| Double DQN | 8502 | loop / loop / 13 | loop / loop / loop | 13 / loop / loop |
| Double DQN | 8503 | loop / 15 / loop | loop / 17 / loop | loop / loop / loop |
| Double DQN | 8504 | loop / loop / loop | loop / loop / loop | loop / loop / loop |
| Double DQN | 8505 | 13 / loop / 15 | loop / loop / 13 | 13 / loop / loop |
| Double DQN | 8506 | loop / loop / loop | loop / loop / 17 | loop / 15 / 15 |

The number of successes out of 12 went from 1 to 2 to 3 for Rust, 1 to 4 to 3 for Native, and 4 to 3 to 2 for Controls. Goal success changed at least once in 5 Rust cases, 7 Native cases, and 8 Controls cases. Every case changed path and at least one action in each worker. A rising aggregate success count can hide individual regressions.

For example, Rust Double DQN on seed 8505 reached the goal in 13 moves after 896 updates, stayed at the starting boundary after 960, and reached the goal in 15 moves after 1,024. Rust DQN on seed 8504 went from looping between states 25 and 26 to a 13-move solution, then looped between states 28 and 29.

The same seeds recur across lengths, workers, and estimators. These diagnostics give no independent estimate of the failure rate on new seeds or devices. Longer training adds both replay samples and optimizer updates. The target network refreshes every seven updates. Update 896 ends on a refresh, with matching online and target digests on all 36 `verify` requests. Updates 960 and 1,024 end one and two steps after the most recent refresh. This comparison cannot isolate the effect of target refresh, identify a specific operator, or justify choosing a stopping time. See the [target interventions](../targets/README.md) for a different comparison. We collected no timing evidence here.

## What Stops the Policy

The following checks use the stored Q values after training. We chose the diagnostics after seeing the failures. They change neither the original comparisons nor any default.

### How Many Decisions Need to Change

Start at state 36. Charge one edit for each state where the chosen action differs from the first maximum. The [reviewer](routes.py) finds the least number of edits needed to reach state 47. It may change an action before the loop begins. A successful route needs no repeated state, so a shortest path gives the answer. One Edit counts failed policies that can succeed after a single change. Max Edits gives the largest minimum among the failures.

Separately, let `e(a) = 5e-6 + 5e-5 × |Q(a)|` for each entry of the frozen table. The test asks whether independent changes of at most `f × e(a)` can put a successful route among the maximizing actions. It gives ties to the desired route. In one state, action `a` must satisfy `Q(a) + f × e(a) ≥ Q(b) − f × e(b)` for every action `b`. The factor for a route is the largest required factor along it. Min Factor and Median Factor summarize the best route per failed policy. A different route can minimize edits.

| Fit | Worker | Failures | One Edit | Max Edits | Min Factor | Median Factor |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First 1024 | Rust | 9 | 6 | 4 | 62.45 | 347.21 |
| First 1024 | Native | 8 | 4 | 3 | 17.88 | 284.38 |
| First 1024 | Controls | 9 | 4 | 2 | 44.41 | 234.81 |
| 896 | Rust | 11 | 4 | 3 | 2.74 | 195.77 |
| 896 | Native | 11 | 4 | 4 | 16.96 | 372.82 |
| 896 | Controls | 8 | 2 | 3 | 133.48 | 421.64 |
| 960 | Rust | 10 | 6 | 4 | 89.05 | 254.98 |
| 960 | Native | 8 | 3 | 5 | 8.01 | 356.01 |
| 960 | Controls | 9 | 5 | 4 | 48.28 | 420.08 |
| Repeat 1024 | Rust | 9 | 6 | 4 | 62.45 | 347.21 |
| Repeat 1024 | Native | 9 | 4 | 4 | 17.88 | 270.96 |
| Repeat 1024 | Controls | 10 | 5 | 3 | 125.15 | 462.95 |

The smallest factor exceeds 1 even when all ties favor success. Errors within the comparison tolerance applied only to these final scores cannot explain the loops. Earlier rounding can still change a gradient, a bootstrap action, or a later target. The calculation assumes independent score changes. A neural network may constrain them further.

### How Often to Start a New Plan

Use the [exact deterministic model](../../../../../envs/src/grid.rs), discount 0.95, and the same stored action order throughout. Direct selects the first maximum of the trained Q values. For depths 1 through 4, start from the largest Q at each state, set the terminal value to zero and back up every action through the exact model. Both schedules use the same tables. Each trial stops at the goal or 256 moves.

- D1, D2, and D4 reset the horizon to one, two, or four at every move. This is fixed-depth [lookahead](../../../../../../src/rl/mdp/_lookahead.rs).
- B2 and B4 use the [countdown](../../../../../../src/rl/mdp/_lookahead.rs) policies at the remaining depths in a block. For B4 the depths are 4, 3, 2, 1, then 4 again. Each action still depends on the current state. To detect a cycle the reviewer checks both state and phase.
- Each row covers the same 12 estimator and seed combinations. Lost counts D2 successes that fail with D4. Ties and Recovered are overlapping subsets of Lost. Ties allows any path through actions tied for the maximum in f64 at D4. Recovered counts successes with B4 among the losses. Regressed counts failures with B4 among all D4 successes.

| Fit | Worker | Direct | D1 | D2 | B2 | D4 | B4 | Lost | Ties | Recovered | Regressed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First 1024 | Rust | 3 | 2 | 6 | 4 | 2 | 10 | 5 | 2 | 5 | 0 |
| First 1024 | Native | 4 | 3 | 5 | 4 | 4 | 12 | 2 | 1 | 2 | 0 |
| First 1024 | Controls | 3 | 2 | 5 | 4 | 5 | 11 | 2 | 2 | 2 | 0 |
| 896 | Rust | 1 | 2 | 5 | 3 | 5 | 10 | 1 | 0 | 1 | 0 |
| 896 | Native | 1 | 1 | 3 | 4 | 7 | 11 | 1 | 1 | 1 | 0 |
| 896 | Controls | 4 | 2 | 4 | 4 | 5 | 11 | 2 | 1 | 2 | 0 |
| 960 | Rust | 2 | 1 | 3 | 3 | 6 | 11 | 1 | 0 | 1 | 1 |
| 960 | Native | 4 | 1 | 2 | 3 | 4 | 10 | 1 | 0 | 1 | 0 |
| 960 | Controls | 3 | 3 | 5 | 5 | 8 | 11 | 1 | 1 | 1 | 0 |
| Repeat 1024 | Rust | 3 | 2 | 6 | 4 | 2 | 10 | 5 | 2 | 5 | 0 |
| Repeat 1024 | Native | 3 | 3 | 5 | 5 | 4 | 10 | 3 | 2 | 3 | 0 |
| Repeat 1024 | Controls | 2 | 1 | 3 | 4 | 4 | 10 | 1 | 1 | 1 | 0 |

At 1,024 updates Rust DQN on seed 8506 reaches state 24 and stays there under D4. No choice among maximizing ties can escape. B4 uses depth three on the second move and reaches state 25. It finishes in 13 moves. This change needs no new training or model correction. An exact model can still give a poor first move when the horizon keeps resetting against imperfect leaf values.

The four-step countdown recovered all five D2 to D4 losses for the repeated Rust fits. Two of these losses could also be avoided by selecting a different maximum. The result depends on the fit and the depth. At 960 updates Rust Double DQN on seed 8505 succeeds with D4 and loops with B4. At 1,024 updates Rust Double DQN loses two D2 successes under B2, on seeds 8505 and 8506. These are observations on one deterministic task with known transitions. The tables do not compare compute costs, establish a benefit for sampled search, or support choosing a horizon on new tasks.

## Reproduce

The [archive](../../../../measurements/index.md#q-learning) contains the original JSONL. The SHA-256 digests below cover each file before compression.

- [Protocol](protocol.md) `c0474b33c3939b40ddc30dc73e6f3a3dc64f8ec218f76de9ef0b158e72997de4`
- [Original replay](../../../../measurements/index.md#q-learning) `f3e10cb3324ed25f0c0449808912b5a24562643b6f0106cd72ba29e9f360680a`
- [Repeat](../../../../measurements/index.md#q-learning) `b0a464a1b2c76ca93071f9ebdd736192bbb6cc90778dc5c656e102d864e3dc78`

Run offline from the repository root with Python 3.11 or later. The reviewer checks the digests and all seven tables in order. The `--render` option prints the README with tables regenerated from the two archives. It preserves the prose and leaves the file untouched.

Each `--witness` command prints the first differing loss and Q positions, weight checks, loss prefixes against the original and repeat in that order, paths through the goal or first repeated state, and states whose actions changed. Loss steps and flattened Q positions start at one.

```sh
study=crates/bench/compare/training/quality/repeat
python3 -BS "$study/review.py"
python3 -BS "$study/review.py" --render | cmp - "$study/README.md"
python3 -BS "$study/test_review.py"
python3 -BS "$study/review.py" --witness double 8505
python3 -BS "$study/review.py" --witness double 8503
python3 -BS "$study/review.py" --witness double 8502
```

The [independent Rust check](check.rs) builds the environment with `CliffWalking::model`. It uses the archived legal order for each decision and the public `Mdp::countdown` for all four planning depths. Direct and the four planned levels agree with the offline reviewer on all 26,640 first actions and maximizing sets. The offline reviewer separately computes trajectories, edit counts, and tolerance factors. Run from the repository root with Rust 1.91 or newer.

```bash
scripts/test/archive --planner
```

The [audit script](../../../../../../scripts/test/archive) sends the output of `review.py --decisions` to the Rust checker. It checks the direct start and mean returns on all 216 saved networks. The [start returns](../../../../measurements/samples.md) (`returns.tsv`) use the original 1,024-update fits only. Each row averages six DQN and six Double DQN fits. The worker identifies the source of the Q values. Rust evaluates all schedules on the same model for 256 decisions with a discount of 0.95, integrating over every possible successor. The last two columns count fits on which B4 beats or loses to D4 by more than 1e-9.

With the Rust fits, B4 improves the start return on eight CliffWalking fits and hurts one. A policy that reaches the goal can still take a longer route. On the slippery lake one improves and one regresses. On inventory four regress and none improve. This check compares the planning schedules with fixed scores. It does not measure training speed or establish a general advantage for counting down.

For new measurements use the [A16 setup and build](../README.md#repeat-on-an-a16), including the original run. Keep that environment, executable, and output directory. The collector requires a new output path. Add `--readme` to the last command to check the published results and raw bytes.

```bash
study=crates/bench/compare/training/quality/repeat
python3 -B "$study/collect.py" "$CARGO_TARGET_DIR/release/examples/q_control" "$out/repeat.jsonl"
python3 -BS "$study/review.py" --primary "$out/run.jsonl" --raw "$out/repeat.jsonl"
```
