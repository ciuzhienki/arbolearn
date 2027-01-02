# Two Ways to Reverse an Averaged Decision

**All nine source networks can prefer the same action and two implementations of the mean can disagree.** These are constructed checks of strict preferences. They establish no frequency or return advantage.

## Accumulation and Projection

The [probe](probe.rs) uses two fixed rows, 16 hidden units, and legal actions in order `[2, 0]`. Each source network prefers 2 by more than 0.01562. No optimizer step or change in batch size intervenes. Let `u = 2^-24` and repeat `z = (1/8, 1/8, -1/4)` three times. Averaging the two factors of a product separately removes a positive `z²` term.

1. Slot 2 scores `1 + k·u + (1 + z)·z - 1 - z` against `u` for slot 0. In order, `k` takes the values `(-2, -1, 2, 2, 2, 2, 2, 0, 2)`. Adding the weights in `f64` and dividing once puts the first weight exactly halfway between `1` and `1 + 2u` in `f32`. It rounds to 1. The [recursive uniform mean](../../history/average.rs) ends one `f64` step higher and rounds to `1 + 2u`. The scores after projection are `[0, u]` and `[2u, u]`. The winner changes from 0 to 2 even though neither comparison is tied.
2. Slot 2 now scores `(1 + z)² + u/2 - 1 - 2z` against `u/4`. Keep the same summed model for every evaluator. In `f32`, adding `u/2` to 1 before subtracting 1 gives zero. Cancelling 1 first gives `u/2`. The public policy with either reduction selected 0 here. The [CPU plan](../../../../../burn/bench/q_control/plan/cpu.rs) combined lanes 0 and 4 first and selected 2. The check accepts either endpoint on each backend, including agreement across all three. A passing test alone does not establish a backend difference.

The final absolute score gaps are `u` in the first construction and `u/4` in the second, about 5.96 and 1.49 times `10^-8` respectively. The deliberately small gaps make the rounding order decisive here.

The [Burn example](../../../../../burn/examples/average.rs) uses an ordered sum followed by a single division. Preserve both operations for exact replay. Both algorithms need one `f64` vector, 792 bytes here. The optional run loads the [CPU accumulator](../../../../../burn/src/planning/_average.rs) from source and checks its output weights and scores. Every input weight in these constructions is exact in `f32`. Freeze the projection order separately when comparing policies.

## Resume the Sampler Too

The [replay check](pause.rs) trains a public DQN from seed 11. The high bit of each draw sets two terminal rewards in a four-row batch. The learner reads weights every eight steps from 32 through 96. Pauses at 53 and 69 follow three and five reads respectively. They straddle the first active read of the final five. Both restores run in the same process as the uninterrupted learner. The check leaves recovery in another process untested. Each restore starts from seed 12 with the same learner settings. Before another update, the target must match the online weights from step 49 or 63 respectively. It must differ from the current online model.

Through step 112 the restored and uninterrupted runs agree on every subsequent random word, report, online and target weights, and three averages. The check tracks nine target copies at multiples of seven and compares final action gaps for all three policies. The extra 16 steps test continued optimization.

The [learner checkpoint](../../../../../burn/src/dqn.rs) held 6,668 bytes including Adam. Save the sampler position alongside it when draws affect future updates. Here that took four 64-bit words. The history checks reject a wrong rule, planned or completed read count, or parameter count. Only the stable window checks menu widths here. The caller must preserve observation and action identities and read times. The serialized exponential average with factor 0.25 and the final-five average each took 860 bytes. The stable window took 878. A [grouped CPU fit](../../../../../burn/bench/q_control/plan/mod.rs) exposes only reports between groups. A new fit starts over. The separate [CPU cursor](../../../../../burn/bench/q_control/plan/cpu/decision.rs) borrows its replay plan and requires explicit target copies.

Restarting seed 37 after step 53 changed the next twelve high bits from `010100100110` to `010110011000`. The negative control requires the first different reward and online weights at step 58, a different target at step 63, and different final-five weights and scores. The final-five policy's second-state score difference `Q(2) - Q(0)` moved from +0.03116 to −0.14859 here. The sign change from reseeding can depend on the backend.

## Reproduce

The Python checks use exact fractions and an independent sampler. The two optional runs use cached locked dependencies and a temporary executable in `archives/lab/`. They require no measurement archive. We used Linux x86-64, [HW4](../../../../measurements/hardware.md), Rust 1.101.0, release libraries, `rustc -O`, and one Rayon thread. The second Rust build adds `cpu-fast,mlp-plan`. No timing comparison is intended.

```sh
d=crates/bench/compare/compute/system/order
python3 -BS "$d/test_order.py"
python3 -BS "$d/run.py"
python3 -BS "$d/run.py" --plan
```
