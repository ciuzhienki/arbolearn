# Can a Search Trust an Early Decision?

A search can be wrong even when the next checkpoint recommends the same action. The [calibrated stopping rule](pricing.md) measures a possible improvement over an incumbent. A different question matters when replacing a full search. **How often can stopping make the decision worse than it would be at the visit cap?** The validation below needs only the two recommended actions to check this risk.

## Check a Frozen Rule Before Deployment

Use the proxy radius and paired price from independent calibration. Keep the complete schedule at 8, 16, 32, 64, and 128 visits. At a candidate stop, record the proposed action. Continue the same tree to 128 visits and record the ordinary final choice. Future readings must be hidden from the stopping rule. No online deployment needs to run both policies.

For a fixed rule and a fixed continuation, define harm as choosing an action of lower expected value than the full controller at that root. The event of harm is contained in the event of a different action. A tie or an improvement also counts as a disagreement. This comparison assumes that the same action leads to the same continuation distribution, including any state passed to the next decision. Reusing additional search statistics in a future controller can break that assumption.

For each task take a fixed panel of independent validation roots. Use the fixed-sample [bounded mean](../../../crates/validation/src/mean.rs) for the fraction of disagreements among roots at which the rule stops. Use one sample per such root. Conditional on the count, these sample the distribution of independent roots given an early stop. A zero count leaves the whole interval. The upper endpoint of a two-sided 95% interval spends 2.5% in that tail. Enable the frozen rule only if this endpoint is at most 10%. Each rule has a separate confidence statement. Selecting the best among many rules based on the same data would require simultaneous error control or fresh validation.

```rust
use arbolearn_validation::BoundedMean;

fn enable(pairs: impl IntoIterator<Item = (usize, usize)>)
    -> Result<bool, Box<dyn std::error::Error>>
{
    let mut mismatch = BoundedMean::new(0. ..=1., 0.05)?;
    for (early, full) in pairs {
        mismatch.observe(f64::from(early != full))?;
    }
    Ok(mismatch.fixed().1 <= 0.1)
}
```

Even with no disagreements, 35 early stops are insufficient. The upper bound at count `n` is `1 − 0.025^(1/n)`, so 36 suffice here. A bound on frequency says nothing about how severe a single loss can be. It also gives no guarantee that the full controller is optimal. The tolerance for changing actions and the [marginal risk used to calibrate forecasts](calibration.md#check-correlation-and-stopping-cost) happen to be equal. They test different events.

## Check What Changed Between Reads

Each stricter rule can only cancel a proposed stop. If a check fails, continue to the ordinary final recommendation. There is no second attempt. Each step uses quantities available at that checkpoint and the same calibrated schedule.

1. **Base** stops when the incumbent's remaining gain bound falls below the cost of the next block, including equality.
2. **Veto** also requires the proposal to match the ordinary search recommendation at that checkpoint.
3. **Wait** also requires the next ordinary recommendation to agree. If the next read is the cap, there are no visits left to save.
4. **Renew** uses `SearchReview::read` to check the next forecast on its own. The incumbent must survive this read and its current bound must fit the cost of continuing. The same radius covers the declared checkpoints. Reading the same tree twice gives no independent evidence.

The ordinary `SearchReview` accumulates the minimum of its valid bounds. Under simultaneous coverage, a small earlier bound stays valid. Outside coverage, one confident error can persist after the lead disappears. The fresh read provides a way to decline that stop. It can also reject good stops.

We added each check after inspecting the preceding group and froze it before evaluating the next one. Each group starts with a new panel for the disagreement check. In the first four groups, validation uses 1,024 roots and each of two test panels uses 512 further roots per task. A prefix like 63 denotes seeds starting at 630000. All results below concern a single decision under an optimal continuation. True expected values enter offline scoring only.

| First Evaluation of Rule | Validation Panel | Test Panels | CliffWalking Harm, Base | With Veto | Also Wait |
|---|---|---|---:|---:|---:|
| Base | 63 | 64, 65 | 10 / 342 | 3 / 335 | 1 / 320 |
| Veto | 66 | 67, 68 | 8 / 350 | 7 / 349 | 1 / 333 |
| Wait | 69 | 70, 71 | 12 / 322 | 7 / 317 | 4 / 303 |
| Renew | 72 | 73, 74 | 3 / 332 | 2 / 331 | 0 / 321 |

Each ratio counts harmful decisions among early stops. The veto on the first group and waiting on the first two groups are retrospective comparisons. A veto looked persuasive on the first group, yet prevented only one loss on the second. Waiting reduced losses on its own independent group but still harmed four decisions. It used 96,318 recurrent rows there, against 92,621 for base and 129,356 for full search. The mean increase in regret fell from 0.00286 for base to 0.00122 for wait.

At CliffWalking seed 670330 the incumbent was action 0 while the tree recommended action 1 at visit 64. The veto avoided losing 0.16026. At seed 670058 both recommended action 3 at eight visits. The ordinary recommendation changed to 1 at 16 and stayed there. Waiting avoided losing 0.81171.

At seed 700293 action 3 stayed ahead for four reads even though the estimated lead over action 1 fell sharply. At eight visits it was 2.93270, at 16 it was 0.27017 and at 64 it was 0.08220. The calibrated proxy radius was 1.23823. A fresh check at 16 rejected the zero bound from the first read. Only the ordinary final search changed the action to 1, gaining 0.81171. This root motivated the renewal check.

In the fourth group, renewal also made zero errors relative to full play on CliffWalking. It accepted 308 stops, 13 fewer than wait. Both approaches gave the same decisions while renewal used 1,095 additional recurrent rows. On Contracts, renewal yielded only 25 validation stops. Zero disagreements put the upper bound at 13.72%, which disabled the rule. Waiting had enough evidence to proceed. FrozenLake yielded too few stops to enable any of the rules.

## An Independent Comparison with Larger Panels

We then fixed all four rules. For each task 2,048 new validation decisions at seeds 750000--752047 determine which rules would be enabled. The test panels are 760000--762047 and 770000--772047, for 4,096 roots per task. Across all five groups we used 43,008 distinct task and seed pairs. Every controller in one group shares the same roots and full searches.

The first two numeric columns show the validation disagreements among candidate stops and the upper confidence bound in percent. Test counts describe the hypothetical stops even for a disabled controller. A breach means the true remaining gain exceeded the **original** proposal's bound. Only the subset that passed each successive check is counted. Changes in mean regret and savings apply to deployment after the validation decision. Standard errors use paired changes across all 4,096 test roots, including zeros from fallback. Lower regret is better.

| Task | Rule | Changed / Stops | Upper (%) | Enabled | Test Harm / Stops | Breaches | Regret Increase ± SE | Rows Saved (%) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| FrozenLake | base | 1/22 | 26.35 | no | 0/52 | 17 | --- | 0.00 |
| FrozenLake | veto | 1/22 | 26.35 | no | 0/52 | 17 | --- | 0.00 |
| FrozenLake | wait | 1/22 | 26.35 | no | 0/50 | 17 | --- | 0.00 |
| FrozenLake | renew | 0/0 | 100.00 | no | 0/2 | 0 | --- | 0.00 |
| CliffWalking | base | 9/660 | 2.97 | yes | 19/1325 | 83 | 0.00163 ± 0.00053 | 29.51 |
| CliffWalking | veto | 4/654 | 1.84 | yes | 14/1319 | 77 | 0.00162 ± 0.00053 | 29.44 |
| CliffWalking | wait | 1/640 | 1.02 | yes | 3/1261 | 36 | 0.00024 ± 0.00020 | 26.76 |
| CliffWalking | renew | 0/612 | 0.60 | yes | 0/1202 | 7 | 0.00000 ± 0.00000 | 25.73 |
| Contracts | base | 0/78 | 4.62 | yes | 0/206 | 1 | 0.00000 ± 0.00000 | 4.46 |
| Contracts | veto | 0/78 | 4.62 | yes | 0/206 | 1 | 0.00000 ± 0.00000 | 4.46 |
| Contracts | wait | 0/70 | 5.13 | yes | 0/183 | 1 | 0.00000 ± 0.00000 | 3.90 |
| Contracts | renew | 0/54 | 6.60 | yes | 0/134 | 1 | 0.00000 ± 0.00000 | 2.85 |

On CliffWalking all 19 changes to the ordinary final action under base were harmful. Waiting prevented 16, and checking the current bound prevented the last three on this panel. These last cases were roots 760057, 760739, and 761530. Renewal left 1,202 candidate stops with no observed action changes. A separate 95% interval on these test decisions still allows a conditional disagreement frequency up to 0.31%. Seven remaining gain bounds failed even though complete search picked the same action. The controller can share a mistake with the baseline.

On Contracts the ordinary final action matched every proposed stop under all four rules. Renewal cut the number of stops, giving up savings without an observed quality gain. FrozenLake provided no evidence for deploying renewal. With no early stops on its validation roots the upper bound is 100%. Two stops on the later test panels cannot change that frozen decision. We leave early stopping optional.

## Count the Cost of the Check

One validation search supplies all four results by resuming a common prefix. On the larger panel the full validation cost was 211,763 recurrent rows on FrozenLake, 258,480 on CliffWalking, and 262,144 on Contracts. Earlier calibration of the radius and price required a further 12,636, 16,070, and 16,256 recurrent rows respectively. [Fitting the priors and collecting the independent labels](adaptation.md#price-of-calibration) also take data. There are no separate depth tournaments for this comparison.

The following estimates charge a full validation panel to a single controller. Divide that charge by mean test savings per root and round up. The last column also charges for calibration. The estimates ignore the common initial row, time to fit predictors, and CPU work to inspect each checkpoint. They measure evaluation counts. A faster network or larger batches may change actual timing. Existing full searches logged independently can supply validation data without the added simulation cost.

| Task | Rule | Test Rows, Full → Used | Decisions to Recover Validation | Including Calibration |
|---|---|---:|---:|---:|
| CliffWalking | base | 518,468 → 365,461 | 6,920 | 7,350 |
| CliffWalking | veto | 518,468 → 365,845 | 6,937 | 7,369 |
| CliffWalking | wait | 518,468 → 379,749 | 7,633 | 8,107 |
| CliffWalking | renew | 518,468 → 385,054 | 7,936 | 8,430 |
| Contracts | base | 524,288 → 500,880 | 45,871 | 48,716 |
| Contracts | veto | 524,288 → 500,880 | 45,871 | 48,716 |
| Contracts | wait | 524,288 → 503,840 | 52,511 | 55,768 |
| Contracts | renew | 524,288 → 509,328 | 71,775 | 76,226 |

## Use the Check at a Root

Call [`SearchReview::read`](../../../crates/validation/src/search.rs) with the ordinary recommendation and values in a common slot order at every scheduled checkpoint. A read returns `action`, `potential`, `agreed`, and `confirmation`. The following excerpt uses the two costs in units of return. The caller supplies the next read from the same search after draining its current packet.

```rust
let first = review.read(played, values)?;
if first.agreed && first.potential <= cost_to_next {
    let next = review.read(next_played, next_values)?;
    if next.confirmation.is_some_and(|gain| gain <= cost_after_next) {
        return Ok(next.action);
    }
}
```

Use this check only when another scheduled read remains before the cap. Continue the ordinary search on rejection. The [complete example](../../../examples/budget/pricing/shadow.rs) compares this rule with the three weaker checks. Calling `observe` without an ordinary recommendation clears consecutive agreement. A malformed read returns an error and preserves the previous state.

## Replay

```sh
cargo run --locked --release --example budget -- --shadow
target/release/examples/budget --shadow-failures
target/release/examples/budget --explain Cliff 700293
cargo test --locked --release --example budget replay_shadow_failures -- --ignored
```

The [Rust comparison](../../../examples/budget/pricing/shadow.rs) resumes a single tree after a prospective stop. Each check uses only the information available to the controller. Labels and final choices are held back until all prospective decisions are recorded. The report prints the first proposal's bound for all variants so the accepted subsets remain comparable. `--explain` also shows current and cumulative bounds on the running proposal at each visit checkpoint.

The [saved cases](../../../crates/bench/measurements/index.md#budget-regressions) contain 499 roots that disagreed with full play or breached a gain bound and 180 summaries by rule, task, and panel. The three `shadow-*.txt` files record the first proposed visit, then `candidate > full`. The flags are `D` for a different action, `L` for a proxy bound breach, `T` for a true bound breach, and `H` for a loss above `1e-9`. The first check that rejected the proposal is `V` for the current vote, `W` for waiting, or `R` for the renewed bound. Cases without a rejection flag passed all the checks. The summaries also protect the enable decision and measured evaluation counts.
