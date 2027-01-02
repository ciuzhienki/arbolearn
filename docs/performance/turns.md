# Search and Train on Alternating Turns

[Run the example](../../crates/burn/examples/latent_turns.rs) with the CPU backend. It needs Rust and the default Burn features.

```sh
for seed in 71 72 73 74 75 76 77 78; do
  cargo run --release --manifest-path crates/burn/Cargo.toml --example latent_turns -- "$seed" 224
done
```

## Check the Teacher Before Fitting

Start with one through six stones and either player to move. Each takes one or two stones. Whoever takes the last stone wins. At a multiple of three every move loses to perfect play. At other counts there is one winning move. A player zero win pays +1 in the first coordinate, and a loss pays −1.

For each start, enumerate eight action prefixes. The first three decisions explore both slots when possible and subsequent moves take one stone. This gives 252 transitions, with repetitions and coverage of all 22 legal state and action pairs. The rules teacher uses uniform priors, zero leaf values, no noise, sequential halving, 96 visits and `Rule::Argmax`. Every label describes the search before the recorded action. Replacing the behavior action with the teaching action would associate the ensuing reward with the wrong move.

For player zero the following searches used the ordinary bound on payoffs of [−1, 1]. The first two result columns use the earlier stopping rule with forced root search enabled. The last column uses the same setting after the [change to proof handling](../../src/search/_bounds.rs).

| Stones | Visits before Stopping | Earlier Label | Refined Label |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1 |
| 2 | 2 | 1 | 1 |
| 3 | 4 | 0 | −1 |
| 4 | 6 | 0 | 1 |
| 5 | 11 | 1 | 1 |
| 6 | 19 | −0.06667 | −1 |

At three stones, taking two gave a proven loss. Taking one could still give any result in [−1, 1]. Either way taking one was at least as good. That sufficed to select it. Its current mean of zero was still a poor value target. A finite teacher can now keep visiting the selected edge. Ordinary move selection retains the early stop. A [second test](../../src/search/_solving/_targets.rs) checks the chosen move and return by exhaustive minimax at all reachable, live tic-tac-toe boards with three empty cells. It masks one move on a second search of the same tree.

## Evaluate Every History

Each fit uses a hidden width of 32, 224 Adam updates, a rate of 0.02, 48 windows per update, and up to three supervised transitions per window. The training stream draws uniform starting rows. At evaluation, reset the encoder at every start. For the remaining decisions, feed back each executed action, its actual reward, and the next observation. Enumerate all legal continuations, including prefixes absent from replay. Compare the direct policy and two MCTS implementations, each with a search budget of 32 and a depth limit of two for the planners.

The table gives the median and largest of eight per-fit maximum absolute errors on [HW9](../../crates/bench/measurements/hardware.md). Use `Shape::new` for the plain encoder or `Shape::gated` for the gated experiment. The first row also uses the earlier search labels and only one step of context. The other rows allow six steps. Both the labels and history length changed between the first two rows.

| Encoder and Context | Reset Reward | Reset Value | Reward with History | Value with History |
| --- | ---: | ---: | ---: | ---: |
| Plain, earlier labels, one | 0.319 / 0.482 | 1.056 / 1.073 | 0.872 / 1.087 | 1.368 / 1.772 |
| Plain, six | 0.199 / 0.289 | 0.091 / 0.166 | 0.136 / 0.234 | 0.093 / 0.243 |
| Gated, six | 0.131 / 0.192 | 0.050 / 0.064 | 0.141 / 0.214 | 0.118 / 0.164 |

With seed 71 on Arm and the original labels, increasing history alone changed the maximum reward error after a prefix from 0.741 to 0.194 and the value error from 1.327 to 1.091. With the refined labels those errors were 0.234 and 0.083. This isolates a substantial error in the teacher even after supplying the full available history.

All three controllers selected every unique winning move on all eight fits under each configuration, including 64 at reset and 544 with histories. With the refined teacher both encoders predicted all 496 nonterminal actors and masks and all 976 continuation classes after prefixes correctly. The earlier run missed two masks and one continuation. The positions overlap training. This checks the path from labels through replay and back to search. It cannot establish transfer to new games.

## Search Each Distinct Learning Row Once

For a [changing teacher](../design/latent.md#refresh-the-teacher-on-sampled-windows), store a copy of the position and a seed with each transition. Sample 48 windows of up to three learning steps per update. At each step the teacher sees the actual game state before the move. The learner sees at most six preceding steps and unrolls the recorded actions. Run both commands with seeds 71 through 78 in alternating order.

```sh
cargo run --release --manifest-path crates/burn/Cargo.toml --example latent_turns -- 71 224
cargo run --release --manifest-path crates/burn/Cargo.toml --example latent_turns -- 71 224 --reanalyze
```

On HW9, the eight fits together requested labels for 168,045 learning steps. Sharing a search for every repeated replay row within an update reduced the count to 136,652, a saving of 18.7%. The number of training windows stayed at 86,016. The static teacher needed only 252 searches per fit up front. Median process times including evaluation were 0.323 s with those stored targets and 0.444 s with online reanalysis. These measurements use one process per configuration and seed.

Both runs reported the same move, actor, mask and continuation counts and the same maximum errors to five decimal places on every seed. With the same seed 71 on Arm, the maximum error for carried values in reanalysis mode fell from 0.47643 at 112 updates to 0.08290 at 224. Both had 68 of 68 winning decisions for each controller. These checks use an exact, fixed teacher. A teacher that learns between updates can change the supervision.

## Precision of the Packed Model

For multiple players a rounding change near zero can switch an actor or remove a legal response. The [cancellation test](../../crates/device/tests/latent/turns.rs) combines opposite weights and a small negative bias. Losing the bias would admit a slot at the zero threshold. The [packed predictor](../../crates/device/src/nn/_latent/turns.rs) rounds products to the snapshot precision before adding them and computes the imagined tanh in double precision before rounding the activation. On [HW5](../../crates/bench/measurements/hardware.md) the general-sum test exposed a maximum Q error of 3.59 × 10⁻⁸ with the earlier activation. The current test passes the original 10⁻¹⁰ check.

### Time Scalar Search on HW5

These [synthetic comparisons](../../crates/device/bench/latent.py) measure scalar search at depth two against JAX 0.12.2. Each process measures 105 warm calls. Times are milliseconds. The first call includes runtime compilation. The current and previous Rust builds ran in the same process as JAX. Compiler caches can differ across runs.

| Hidden | Actions | Candidates | Roots | Visits per Root | Rust First | JAX First | Rust Median / P95 | JAX Median / P95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 65 | 4 | 16 | 800 | 3156 | 4751 | 33.053 / 33.423 | 118.189 / 119.421 |
| 128 | 65 | 4 | 64 | 800 | 1991 | 7795 | 37.155 / 37.557 | 136.302 / 137.681 |
| 128 | 32 | 4 | 128 | 256 | 1654 | 8546 | 8.765 / 8.863 | 50.182 / 50.407 |
| 64 | 4 | 2 | 512 | 64 | 3167 | 4007 | 5.496 / 10.354 | 10.634 / 19.203 |
| 32 | 17 | 4 | 256 | 128 | 1562 | 8627 | 6.140 / 7.213 | 23.094 / 26.995 |

Use the [device benchmark setup](latent.md#reproduce) and substitute the dimensions above.

```sh
python3 crates/device/bench/latent.py --cuda 0 --widths 128 --actions 65 --candidates 4 \
  --budget 800 --depth 2 --batch 16 --repeat 105 --require-no-slower
```

These timings do not compare multiplayer training with JAX. The multiplayer tests compare Rust search implementations on the same saved model.
