# Coupled Rollouts at Fixed Width

## Question and Scope

Can a rollout comparison remove all sampling error in a decision without estimating either action value exactly? Test exact differences under linear dynamics and quadratic rewards. Check where the result fails. Use the observable difference of a sign pair as a control variate on the same two trajectories and as a linear correction on later trajectories.

This is an exact mechanism check. Freeze this file and the evaluator before enumeration. The finite laws give population quantities. There is no fitted policy, seed selection, validation split, or sampling interval. Report every case, including ties and adverse cases. A favorable result warrants further study only. No search default or public interface changes.

## Finite Models

Use two actions. Plan 0 starts with zero control. Plan 1 starts with control −1. Each follows the same fixed feedback thereafter. The horizon H is two or three steps. Start at `x = 1`. At each step the reward is `−x² − u²/4`, the discount is 7/8, and the continuation uses `u = −x/2`. Finish with `−x²`. Write `m = 3x/4 + u`. Use an independent fair sign z at each depth.

| Case | Next State |
| --- | --- |
| Linear | `m + z/2` |
| Scale | `m + (1 + m/2) z/2` |
| Clip | `m + z/2` limited to [−1, 1] |

Add two direct stress tests, with no discount. For Even the action a in {0, 1} selects a two-step process with terminal payoff `a − (a z₁ + a z₂)²`. Include a in the state. For Reverse one step pays `−z` on action 0 and `z + 1/4` on action 1. Check asymmetric noise, an incorrect planning horizon, and a pure three-sign interaction separately by hand.

## Fixed Designs

Address signs by replication and depth. A trajectory consumes the corresponding coordinate even if a transition ignores it. Sharing means copying a sign at the same coordinate. Reusing the same seed with arbitrary consumption would not specify this coupling.

Charge four trajectories per action, `8H` transitions, and `1 + 8H` prediction rows including the shared root. Every comparison receives the same two actions. Let Y denote a realized trajectory return and D the return difference of action 1 minus action 0. Use the largest estimated return. The main error rate resolves ties in favor of action 0. Also calculate regret under ties favoring action 1 and under fair random ties.

- Independent uses separate tapes for all eight trajectories.
- `XDD` separates the first step. At later steps share a transition only when the two trajectories meet at the same state and time under identical continuation. Repeat four times. This follows [Theorem 2 for policies that agree after one step](https://arxiv.org/pdf/2605.04732#page=5).
- Shared uses four independent tapes, each common to both actions regardless of state.
- Separate pairs uses two independent tapes per action and also runs their negatives.
- Shared pairs runs two common tapes and their negatives.
- Pilot runs a common pair `z, −z` followed by two independent common tapes v and w. Average all four differences.
- Projection uses the same calls as Pilot. Let `O = (D(z) − D(−z))/2`. Subtract `O z·v/H` from `D(v)` and the analogous quantity from `D(w)` before averaging. Only the pilot estimates the coefficient. This requires observable sign coordinates.

Independent uses ordinary samples. `XDD` needs state equality and shared future randomness. Shared tapes require access to matching draws, and paired designs require a simulator supporting sign reversal. Projection alone exposes the coordinates to the estimator. It remains unbiased here because the pilot and test tapes are independent with symmetric distributions and zero means. For independent fair signs, variance falls relative to Pilot only if linear energy exceeds higher odd energy. Report both.

Include a privileged zero-innovation calculation for context. It costs one trajectory per action and asks for outcomes outside the support of the sign simulator. It cannot win a comparison.

## Evidence

Enumerate complete laws with rational arithmetic, combining equal payoffs by probability addition. Check the exact target gap, bias, variance, probability of choosing a strictly inferior action, tie probability, and expected regret. Distinguish the cost of one hypothetical decision from the calls needed to construct the finite table.

Require every sign design to be unbiased. Require zero gap variance for shared pairs on Linear and no variance increase for `XDD` relative to Independent. Compare the projection with its uncorrected pilot and all fixed alternatives. Check the variance difference against the linear and odd components of D. Screen Shared pairs against Independent, `XDD`, Shared, Separate pairs, and Pilot. Screen Projection against those five and Shared pairs. For each tie rule require mean regret over Linear, Scale, and Clip at each horizon to match or beat every control. Also require strictly lower regret than all controls together on at least one Scale or Clip case. Require Projection to match or beat Pilot on each of the six control problems. Advance a design for further research only if it passes under all three tie rules.

Treat Even and Reverse as checks on the scope of any guarantee. Report variance improvements separately from changes in action quality. These two horizons change the target. They give no independent replication or measurement of scaling with width.
