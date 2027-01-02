# A Bounded Backup from Discovery Orders

**One post-processing step reduced mean squared payoff error by 17.0% and 28.6% on two new panels.** It reused the four existing [exact scored draws](../gradients/README.md). It made no additional model requests. This is a result about the expected score of a fixed policy on a single step. It gives neither a better move nor an exact policy vector on each packet.

## What to Retain

The sampler requests the distinct actions in four independently stopped lists. Keep every ticket and the original random words when selecting the four actions. For a separate estimate of the expected mover score, concatenate the lists and record actions in order of first appearance. Average analytically over all possible lengths, repeats, and unobserved list boundaries compatible with that order. Repeat in both directions at the four list boundaries and take the mean.

The [derivation](order.md) and [independent Markov chain check](verification/README.md) give a bounded estimator with the required mean for fixed replies. With N tickets and d paid actions, each pass takes `O(N+d²)` work and `O(d)` scratch space after compression. No tree or numerical integration is required. The eight views are correlated.

An alternative [averages over all discovery orders too](positive.md). It guarantees a reduction in variance against the integrated anchor for any linear projection that varies across labels. Its cost is exponential in d. The [independent rational construction](exact/README.md) identifies where that guarantee stops. With two actions on the entire menu it attains the [convex oracle floor](../gradients/bounded/floor.md). With three it can already lose to a different estimator.

## Try the Experimental Adapter

Use [request.rs](request.rs) beside its local dependencies in this checkout. This is a comparison adapter. It computes both the original anchor and the eight-order estimate. The tests compare the requested indices, winner scores, and final generator state to the unmodified sampler on 512 inputs.

```rust
mod request;
use request::{Output, Reply, Request};

fn score_four(
    prior: &[u64],
    low: u64,
    high: u64,
    next: &mut impl FnMut() -> u64,
    evaluate: impl Fn(usize) -> (u64, f64),
) -> Result<(Output, f64), &'static str> {
    let plan = Request::draw(prior, low, high, next)?;
    let replies: Vec<_> = plan.needs().iter().map(|&action| {
        let (multiplier, score) = evaluate(action);
        Reply { action, multiplier, score }
    }).collect();
    plan.finish(&replies, next)
}
```

Supply positive integer priors summing within `u64`, strict bounds `0 < low < high`, a multiplier within those bounds and a score in [−1,1] for each action. Scores, multipliers, and the menu must remain fixed. Supply independent uniform words throughout. The action law is exact for this integer target. The scalar uses binary64. The number of tickets is unbounded. Avoid this design for strict deadlines or extremely loose bounds.

## Results on Fresh Games

We froze [the protocol](protocol.md) after the [development screen](development.md). We used a new set of 16 games for agreement and costs, then two blind panels of 32 games each. All use the same 19×19 Go network, rules, and three turn windows. The service evaluated 1,806 sparse successors and 50,130 full successors across the two test panels. The [ledger](../../../../measurements/samples.md) (`tables/service.tsv`) includes the setup and both root requests. Replaying the stored scores for 1,024 additional packets per position involved no further neural calls. Each panel contributed 98,304 paired packets.

| Readout | Squared Error A | Squared Error B | Host Mean per Packet | Host P99 |
| --- | ---: | ---: | ---: | ---: |
| Mean of winners | 0.0032070 | 0.0024499 | n/a | n/a |
| Ticket probabilities | 0.0020461 | 0.0012864 | n/a | n/a |
| Integrated anchor | 0.0002411 | 0.0001211 | 0.71 µs | 1.90 µs |
| Paired cuts | 0.0002134 | 0.0001028 | 2.38 µs | 13.90 µs |
| Cyclic cuts | 0.0001937 | 0.0000898 | 43.44 µs | 481.77 µs |
| One order | 0.0003486 | 0.0001264 | 0.63 µs | 2.47 µs |
| Both directions | 0.0002325 | 0.0000933 | 1.17 µs | 4.45 µs |
| **Eight orders** | **0.0002000** | **0.0000865** | **4.47 µs** | **17.66 µs** |
| Set through eight, then paired | 0.0001951 | 0.0000911 | 3.94 µs | 16.27 µs |
| Set through eight, then cyclic | 0.0001839 | 0.0000835 | 42.57 µs | 484.49 µs |
| Signed correction | 0.0002228 | 0.0000860 | n/a | n/a |
| Imputation | 0.0001885 | 0.0000847 | n/a | n/a |
| Unbiased convex oracle minimum | 0.0000306 | 0.0000058 | n/a | n/a |

[Host means](../../../../measurements/samples.md) (`tables/clocks.tsv`) are medians across 16 warm passes over 6,144 validated compact inputs. The single-request percentiles use a separate interlaced pass. They exclude compression, common validation, the network, and sampling. The eight orders cost 6.34 times the original anchor, 1.88 times paired cuts, and 0.103 times cyclic cuts. These numbers do not measure the adapter above. See the [full matrix](../../../../measurements/samples.md) (`tables/matrix.tsv`), [charged work and floors](../../../../measurements/samples.md) (`tables/cost.tsv`), and [agreement on 240 physical requests](../../../../measurements/samples.md) (`tables/agreement.tsv`).

## What Passed and What Failed

The eight orders passed [both panel decisions](../../../../measurements/samples.md) (`tables/tests.tsv`). Compared to the anchor, mean loss improved on all 64 games. The [game comparisons](../../../../measurements/samples.md) (`tables/games.tsv`) give descriptive paired 95% bootstrap intervals for the difference of [−0.0000655, −0.0000231] and [−0.0000584, −0.0000180]. Against paired cuts the wins were 31/32 and 29/32. All four exact sign tests passed after multiplying their probabilities by four. The interval for **mean loss against paired cuts on A** still crosses zero. No significant mean advantage follows from counting wins.

- The [worst absolute error](../../../../measurements/samples.md) (`tables/exceptions.tsv`) rose from 0.257 to 0.368 on A and from 0.211 to 0.238 on B. Game 9 of A0 at turn 215 paid for nine actions covering 46.2% of prior mass. Its eight estimates ranged from −0.728 to −0.224 against a full mean of −0.759. Exact rational replay confirms the variation. In game 3 of B0 at turn 215 the full mean exceeded **every paid score**. Some error was inevitable for any convex combination of those scores.
- Conditioning on the set for up to eight replies and otherwise using [cyclic cuts](cuts/README.md) gave lower average errors on both panels. It cost 9.5 times the eight orders. The faster switch to paired cuts improved on the anchor in every game and took 3.94 µs. It beat the eight orders only on panel A in mean loss. Both switches are secondary comparisons.
- Imputation achieved lower loss than eight orders on both panels with mean errors of +0.00391 and +0.00422. The signed correction left the paid interval 12 times, including two exits from [−1,1]. No bounded estimator missed its range check.
- Never switch to the set method because a list is long. For two equally likely actions, multipliers and bounds 1 and 2, and four lists, switching only for four tickets biases the high action's mean mass by [−17/40448](test_positive.py).

**Use the eight orders only as an experimental single-step readout.** Retain the original search defaults. This protocol verifies neither recursive estimates nor performance on a second network. A dense training target, a signed derivative, a move, and a value estimate have different requirements. See [reproduction](reproduce.md) for the original commitments, tests, archive review, and fresh runs.
