# When a Policy Label Loses a Small Action Gap

**The mechanism exists. Stop before training on this family.** With two possible predictions, the affine target preserves enough signal to outperform any single temperature applied to the individual three-action observations. Pooling the two equivalent risky actions first makes ordinary binary softmax optimal. A single integer count gives the same optimal decision. There is no remaining return to gain over that control using the same evidence.

## What Changes the Decision?

One safe action pays zero. Two risky actions independently pay +1 or −1. Their common mean is either +1/32 or −1/32, equally likely for a complete problem. Observe n samples of each action. Fit by comparing the exact cross entropy of two possible predictions. The two risk logits are zero. The safe logit must be either +3/8 or −3/8. This is a constructed output restriction. It makes no assumption about the precision of an ordinary Burn network.

For a row of K observed returns Y and a common bound B on their range, the affine policy assigns each action i the probability `(1 + (Yᵢ − mean(Y)) / B) / K`. Use B = 2 here. The average label preserves every ordering of the empirical action means. Conventional softmax can give the same order at low inverse temperature. But its best possible probability gap in favor of safe is only quadratic in a small positive advantage, while the affine gap is linear. The [proof](proof.md) shows when this difference crosses the decision threshold of the two predictions. Amplifying the small softmax signal restores the affine decisions. The loss of accuracy comes from the interaction between the margin and the allowed outputs.

## Balanced Accuracy

The [integer calculation](certificate.py) and [binomial calculation](counts.py) integrate over every possible sample. A menu supplies one observation per action. Accuracy is the probability of acting optimally under the equal mixture of the two laws. The `soft_grid` column uses the best of 15 fixed settings. The `soft_upper` column bounds the accuracy attainable by any one common setting, even with sample-dependent selection. Its value may be unattainable. No sampling interval is needed.

| Menus | Separate Means | Pooled Means | Affine | Best of 15 (`soft_grid`) | Upper Bound (`soft_upper`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .515625 | .515625 | .515625 | .515625 | .515625 |
| 8 | .524846 | .548983 | .548983 | .548983 | .548983 |
| 32 | .560040 | .598353 | .598353 | .584320 | .591209 |
| 128 | .628817 | .691334 | .688605 | .603894 | .645784 |
| 512 | .753055 | .841345 | .815826 | .549160 | .647759 |
| 1,024 | .836185 | .921376 | .874662 | .517304 | .614685 |

At 1,024 menus, the affine target gains at least 0.00812 in mean return against ordinary three-class softmax. It loses 0.00146 against pooled means. Each error costs 1/32. All mistakes have the same size. The temperature bound allows one common inverse temperature chosen after seeing the entire sample. It does not cover changing temperature independently on each row.

The [strong controls](proof.md#finite-samples-and-the-strongest-direct-control) explain the result.

- A positive count of double losses minus double wins tells the learner to choose safe. This is the best decision possible on the two equally likely laws. Squared loss on the pooled mean with symmetric output codes also gives that sign. Combining the two risky outcomes into one class before binary softmax achieves it for every positive inverse temperature.
- [Amplifying a small softmax signal](proof.md#rescaling-the-small-signal) matches every affine decision at the six reported sample sizes. The [population separation](proof.md#dependence-on-the-output-codes) holds for safe logits ±h throughout 1/4 ≤ h ≤ 1/2. At h = 1/8 one common conventional inverse temperature already recovers both population decisions. There is no general advantage over softmax without specifying the class of predictions.
- Changing from independent to shared risky outcomes can reverse the preference of the ordinary soft label at identical marginal means. Rescaling a label by its own observed range can also reverse a choice. In the [delay test](test_affine.py), an immediate unit win with probability 1/4 and a discounted loss of 1/4 otherwise have positive mean. Dividing by the magnitude of each observation makes the loss more influential than the win.

## Reproduce

Use Python 3.11 or later with the standard library. These commands need no archive, random keys, network, or training. No validation or blind outcomes were used. The [development protocol](protocol.md) specifies the controls, charges, and trigger for another experiment.

```sh
g=crates/bench/compare/compute/history/affine
python3 -BS "$g/test_affine.py"
python3 -BS "$g/counts.py"
python3 -BS "$g/certificate.py"
```

A caller with bounded, complete teaching rows can already pass a distribution through [policy targets](../../../../../burn/src/planning/_game.rs). The label conversion needs a mean and one scan to write the targets, with no additional deployment model. Keep the value target separate. The [existing exponential update](../../../../../../src/root/_prior.rs) also supports nonuniform priors, and actual search may leave actions unobserved. This example assumes neither a learned prior nor adaptive sampling. It supplies no reason to change either public default.
