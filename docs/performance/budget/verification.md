# Should a Larger Search Replace the Whole Policy?

Requiring two independent blocks to favor 128 visits avoided all 19 losses in 96 new fits. It also missed **28 of 38 improvements**. On the slippery cliff it kept the eight-visit policy every time. The same check accepted nine harmful changes on the original panels. Agreement alone gives no safety guarantee. A [separate test](survival.md) checks whether the frozen critic improves the pooled estimate on the same paths.

## Compare Frozen Policies from Reset

At each state with a choice, the [experiment](../../../tests/adaptive_reanalysis/budget.rs) runs separate [searches](calibration.md) with 8 and 128 visits. It freezes both policies before comparing them from reset.

The [check](../../../tests/adaptive_reanalysis/budget/verify.rs) uses two independent blocks of 64 paired episodes. Flip bit 63 of the fit seed, then draw a seed per block. Both policies share dynamics, payment, and stopping draws within a pair. An independent survival coin with probability 0.9 per step supplies the learner discount in expectation through 512 decisions. Task discounts still apply.

Replay the same scenarios on the fitted model (`fit`) and the true task (`real`). Each rule sees only its own sampled gains. Switch for a positive first block mean (`first`), a positive pooled mean (`mean`), or two positive block means (`both`). After recording all choices, compute [exact expected returns](../../../src/rl/mdp/_policy/_comparison.rs) in the true 512-step task. Both policy values come directly from the transition law. The sampled scores only determine which policy to keep.

## New Fits

We fixed seeds 8370000 through 8370031 before running the comparison and used none for tuning. Entries average the gain over eight visits across 32 fits, including unchanged policies. Full always uses 128 visits. The last column gives Real Both minus Real Mean and its paired standard error across fits.

| Task | Full | Fitted Mean | Real First | Real Mean | Real Both | Both Minus Mean ± SE |
|---|---:|---:|---:|---:|---:|---:|
| FrozenLake | 0.00801 | 0.00423 | 0.00443 | 0.00613 | 0.00348 | −0.00265 ± 0.00128 |
| Slippery cliff | 0.01922 | 0.00043 | 0.00410 | 0.02448 | 0 | −0.02448 ± 0.02059 |
| Contracts | 0.04487 | 0.04487 | 0.04631 | 0.04631 | 0.04631 | 0 |

- On **FrozenLake**, requiring both blocks avoided one loss and missed six additional wins relative to pooling. At seed 8370022 the first block tied. The second favored switching by 0.0625. The true gain was 0.02724.
- On the **slippery cliff**, both blocks tied on 17 fits. At seed 8370008 the means were 0 and 1.5625. Requiring both missed the largest gain, 0.64969.
- **Contracts** changed on just three fits. Both fitted blocks endorsed the loss at seed 8370019. The first real block separated both wins from that loss. Paired Bernoulli payments use the same uniform draw, so the higher true rate can never pay less. Independent payment streams would lose this property.

## Cost of Verification

Each search pays one initial model row per decision state plus the recurrent rows below. Verification counts transitions for both policies in the true task. Identical policies cost zero. We record both blocks for comparison and charge `real-both` only for the first when it fails. Costs are rounded means per new fit, excluding fitting and final evaluation.

| Task | Decision States | Recurrent Rows at 8 / 128 | Real Steps First / Mean / Both | Losses Full / Mean / Both | Wins Missed by Both |
|---|---:|---:|---:|---:|---:|
| FrozenLake | 11 | 88 / 1,136 | 672 / 1,337 / 1,015 | 2 / 1 / 0 | 12 |
| Slippery cliff | 37 | 296 / 4,678 | 1,242 / 2,507 / 1,393 | 16 / 3 / 0 | 16 |
| Contracts | 1 | 8 / 128 | 116 / 243 / 200 | 1 / 0 / 0 | 0 |

## Replay the Original Panels

Each row uses 256 fits starting at 540000 or 550000. The quick test also replays three selected cases per task. Those nine cases duplicate historical fits and stay separate from the new panel. Win and loss counts ignore changes within `1e-9` of zero. Decisions use the strict sign.

| Panel | Task | Full Gain | Real Both Gain | Both Minus Full ± SE | Losses Full / Both | Wins Missed by Both |
|---|---|---:|---:|---:|---:|---:|
| 54 | FrozenLake | 0.00685 | 0.00319 | −0.00366 ± 0.00052 | 35 / 2 | 96 |
| 55 | FrozenLake | 0.00596 | 0.00312 | −0.00283 ± 0.00052 | 31 / 1 | 99 |
| 54 | Slippery cliff | 0.14289 | 0.37122 | +0.22833 ± 0.13813 | 162 / 2 | 88 |
| 55 | Slippery cliff | −0.30963 | 0.41850 | +0.72813 ± 0.46204 | 171 / 4 | 81 |
| 54 | Contracts | 0.08590 | 0.11609 | +0.03018 ± 0.01083 | 16 / 0 | 0 |
| 55 | Contracts | 0.05082 | 0.08576 | +0.03494 ± 0.01003 | 18 / 0 | 0 |

Rare large changes dominate the cliff results. Seeds 540091 and 550052 each gained over 82. At 550223 both searches chose action 2 at the sampled state 10. From reset the full policy lost 82.4911. State 36 contributed −82.5 under the new policy's discounted visits. At seed 540152 the sampled action gained 33.23087 under optimal continuation. The full policy gained 0.40367 from reset, yet both validation blocks tied.

At cliff seed 550077 both blocks favored switching by 0.296875 and 0.21875. The true loss was 0.01255. These are all the harmful `real-both` switches.

- FrozenLake seeds 540214, 540253, and 550254
- Slippery cliff seeds 540248, 540254, 550063, 550077, 550103, and 550148

## Reproduce

```sh
cargo test --locked --release -p arbolearn --test adaptive_reanalysis verify_budget_ -- --ignored --nocapture --test-threads=1
```

Use `verify_budget_fresh` for selected cases and new fits or `verify_budget_history` for the original panels. The prior scale uses pilot seeds 510000 through 510063.

The [72 summaries](../../../crates/bench/measurements/samples.md) (`data/verification.csv`) cover six rules, including `fit-both`. Keep lines starting with `policy_summary,`, remove that prefix, and keep the header once. Each `policy_fit,` line gives a fit's gain as `(j128 − j8) × switch`. For a paired standard error, subtract the two gains within each fit. Divide the sample standard deviation of these differences by the square root of the fit count. The [report](../../../tests/adaptive_reanalysis/budget/report.rs) averages remaining losses and missed gains over all fits. A zero seed indicates no such case above the reporting tolerance.
