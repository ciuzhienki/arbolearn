# One Bounded Payoff from Four Scored Draws

A [signed derivative](../README.md) can improve an independent logit step. Its associated score estimate can escape the original range. For the scalar, integrate over hits on actions whose replies are already known from the other lists. Each holdout uses the remaining tickets to release mass to the current action and a distribution over known actions. Average over the orders of those remaining tickets. The [proof](proof.md) shows that the result is a convex combination with mean equal to the raw posterior payoff for fixed scores.

## Use the Reference

The [Rust implementation](packet.rs) requires only the standard library. Put this function next to `packet.rs`. Supply an independent source of uniform 64-bit words and a function returning one fixed multiplier and score per requested action.

```rust
mod packet;
use packet::{Output, Plan, Reply};

fn request(
    prior: &[u64],
    low: u64,
    high: u64,
    next: &mut impl FnMut() -> u64,
    score: impl Fn(usize) -> (u64, f64),
) -> Result<Output, &'static str> {
    let plan = Plan::draw(prior, low, high, 4, next)?;
    let replies: Vec<_> = plan.needs().iter().map(|&action| {
        let (multiplier, score) = score(action);
        Reply { action, multiplier, score }
    }).collect();
    plan.finish(&replies, next)
}
```

In a batch service, request all indices from `needs()` at once and return them in that order. The sum of positive integer priors must fit in `u64`. Bounds satisfy `0 < low < high`, multipliers lie in the closed interval, and scores lie in [−1, 1]. Pass independent random words through both calls. Preserve every ticket, including repeats. The plan consumes no replies until the entire request is known. Acceptance uses integer rejection sampling. Only the scalar uses binary64.

For four lists, memory grows linearly with the number of actions and tickets. The [integration](packet.rs) takes at most quadratic time in the ticket count. The list lengths have no fixed cap. Very loose bounds can make even a single call impractical. The [Python reference](label.py) also exposes the probability vector for analysis.

The [cross-check](cross.py) reconstructs the 240 physical requests and adds 129 generated packets. The Rust and Python readers agreed on the integer lists and chosen actions. The largest absolute scalar difference was 3.34 × 10⁻¹⁶ or less. Use [the ordinary tests](../reproduce.md) to run just the generated cases.

## Compare Payoff Errors

The [follow-up](protocol.md) used the first 1,024 packets per position from the two **already opened** panels. All methods had identical replies. Each panel contains 98,304 packets from 32 games. The [results](../../../../../measurements/samples.md) (`tables/results.tsv`) give mean squared error against full evaluation.

| Method | A | B | Range and Bias in Real Arithmetic |
| --- | ---: | ---: | --- |
| Integrate acceptance heights | 0.0009805 | 0.0010963 | Bounded and unbiased |
| Also integrate original list boundaries | 0.0004052 | 0.0003002 | Bounded and unbiased |
| Integrate known hits first | 0.0001391 | 0.0000991 | Bounded and unbiased |
| Signed correction | 0.0001135 | 0.0000732 | Unbiased with possible range failures |
| Imputation | 0.0001174 | 0.0000692 | Bounded with possible bias |

Integrating known hits reduced error by 85.8% and 91.0% relative to integrating acceptance heights only. It improved all 64 game means against that baseline and 59 against the stronger pooled control. The [paired game intervals](../../../../../measurements/samples.md) (`tables/games.tsv`) show the losses to both signed correction and imputation. These are exploratory comparisons. The full policy vector still had errors of 0.01645 and 0.01766. Keep the vector and scalar objectives separate.

## What Else Can the Same Queries Supply?

The [scalar lower bound](floor.md) allows an oracle to know the scores of every unseen label. A [later comparison](../../conditioning/README.md) integrates discovery times using just the queries already made. A slower [conditional calculation](../../conditioning/positive.md) removes even the order of discoveries.

## Share Work on the Device

The [first joint kernel](device.md) computed the signed result and then replaced its scalar. It failed the [time limit](../../../../../measurements/samples.md) (`device/latency.tsv`) on all four pages at each size. The [second kernel](shared.cu) shares the known replies, reductions, and quadrature nodes. The two polynomials use different factors. A known occurrence contributes a factor of one to the extra product. Keep the terminal contribution for the remaining occurrences.

| Roots | First Version within 50% | Shared Version within 50% | Median Shared Time Ratio | Largest Paired Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 of 4 | 4 of 4 | 1.1272 | 1.2052 |
| 256 | 0 of 4 | 4 of 4 | 1.1543 | 1.3230 |

Each [page](../../../../../measurements/samples.md) (`shared/latency.tsv`) pairs four timing orders on one input batch. Ratios divide the time of the joint update by that of the original signed update. The extra bounded output **cost** about 13% and 15% on this [HW4](../../../../../measurements/hardware.md). This covers prepared device inputs, the reduction, and a separate student update. [Checks on the served inputs and edge cases](../../../../../measurements/samples.md) (`shared/agreement.tsv`) found absolute discrepancies below 4 × 10⁻¹⁵. One excessive input required the host reference. Short sensor windows cannot establish sustained utilization.

This result supports an experimental single backup. Fresh ticket delivery, a new inference, recursive propagation, and end-to-end training need their own measurements. The [separate delivery study](../device/delivery/README.md) measures the original signed scalar.
