# Can a Complete Bellman Row Confirm an Action Gap?

**Stop before training.** On complete rows an agreement rule has a useful exact invariant and no adjustable coefficient. Yet one simpler control weakly dominates its greedy choices in an entire family with one nonzero gap magnitude. With three magnitudes the rule can extract information inaccessible to fixed parameter averages. A change in the association of sign and magnitude reverses that result without changing the mean reward of any action. In the favorable example the local update has a weak signal at short budgets. The [calculation](proof.md) states exactly what is being compared.

## Proposal

At a state with every legal action already observed, let q be the current score row and Y the usual row of sampled Bellman targets. An action can have its own observed reward, continuation mask, and successor. For any score row z write g(z,a) = max z − z(a), using only legal actions. Before computing the loss, replace the target by

```text
Y′(a) = Y(a) − min(g(q,a), g(Y,a)).
```

Detach both inputs to this correction. It penalizes an action only when both rows say it is behind. Every maximizer of the fresh row stays tied at exactly the same maximum. Every other target remains strictly below it. The best score and its full tie set survive, even if the current network is badly wrong. With one action this is the identity. Maximum differences can overflow in a very large floating-point range, so a production implementation would still need range checks.

The rule can use the online scores already available to train each current state. It needs two legal maxima and a few arithmetic operations per action, no extra model, persistent state, inference work, or validation labels. There is no clock in the correction. Any target network used to form Y still has its own clock. In particular this would leave the Double DQN copies and optimizer intact. Its scores for inferior actions need not be calibrated action values.

The [complete-state learner](../learn.rs#L121-L143) already has both complete rows. The [standard Burn path](../../../../../burn/src/dqn/_batch.rs) generally supplies a selected action per replay record. Completing a partial menu by querying missing actions would violate the equal-budget premise. Grouping records across training dates requires a new target and sampling analysis. Treat the complete row as an eligibility condition.

## Relation to the Literature and Existing Results

- [Increasing the Action Gap, AAAI 2016, Theorem 1](https://arxiv.org/pdf/1512.04860#page=5) bounds the removed amount by a strictly subunit fraction of the old action gap. Our rule can remove the whole old gap. Its elementary guarantee for a fixed fresh row follows from the second cap. The old theorem alone does not justify the proposed update.
- The [PFRL advantage implementation](https://github.com/pfnet/pfrl/blob/master/pfrl/agents/al.py#L51-L72) uses the target model's current-state advantage. The [persistent version](https://github.com/pfnet/pfrl/blob/master/pfrl/agents/pal.py#L63-L70) also uses the same action at the successor. Here the second term compares sampled targets over alternative actions at the original state. A successor need not offer the original action.
- [Clipped advantage learning, AAAI 2022, equation 4](https://arxiv.org/pdf/2203.11677#page=4) uses a ratio to a lower reference and a clipping threshold. [ORAL, IEEE TNNLS 2026](https://doi.org/10.1109/TNNLS.2025.3626536) studies selective amplification using proximity to the optimum. Only the [indexed abstract](https://pubmed.ncbi.nlm.nih.gov/41191465/) was available for that work. No priority claim is made for our specific correction.
- [MINTO, ICLR 2026](https://arxiv.org/abs/2510.02590) uses the lower of online and target estimates at the successor. The [local study](../minimum/README.md) found no adjusted interval excluding zero over the tuned controls. The new proposal changes current labels after that choice. The [consistent update study](../holding/protocol.md) concerns self-transitions. [The ranking study](../retarget/protocol.md) uses empirical transitions, Huber regression, and pairwise ranking. [Contrast](../contrast/README.md) and [Components](../components/README.md) fit shared slopes with additive state effects. None of these local studies establishes the benefit of the new proposal.
- [The current learning summary](../../../../../../docs/alpha/foundations.md#what-should-a-learner-remember) and [Burn configuration](../../../../../burn/src/dqn.rs) describe Huber regression, Double DQN, and a default copy period of 100. This calculation gives no reason to change them.

## What Can and Cannot Improve

With full synchronous replacement and single-network greedy Bellman backups, the same initial state maxima give exactly the same greedy actions and state maxima at every step, even with matched sampled rows. Any improvement has to come from the behavior of a partial or approximate fit, an evaluation mismatch, or a different use of scores. There is no analogous equivalence for online selection followed by evaluation with a stale model.

With a fixed distribution of labels and fresh current predictions at every step, exact updates toward the expected adjusted targets preserve correct winners at a fixed point. Persisting an old prediction changes this conclusion. For an old gap of −1 and a fresh gap equal to +1 with probability 3/5 and −1 otherwise, the raw mean is +1/5. The adjusted mean is −1/5. Holding the old predictor fixed would steer the prediction toward the wrong sign.

For two actions, the adjusted gap splits exactly into the raw gap, a term that retains the old direction using only the new magnitude, and a positive amplification of the fresh gap. Both separate controls deserve equal status. In the [one-magnitude result](proof.md#when-the-unsigned-control-dominates), adding the second term to the first cannot fix an error of the unsigned control. It can introduce new ones.

## A Narrow Positive Example and Its Reversal

Three states share two real coefficients. At a noiseless population update the proposal can distinguish two worlds which every fixed row-independent label transformation loses after projection. The difference appears at the third full step. The same property holds at the unique fixed point. Averaging over all states and worlds, the mean reward gain over a uniform tie decision at the ambiguous state is 1/160. An equally constructed mirror gives a mean disadvantage of 1/160. The two constructions have identical action means, win frequencies, and absolute gap distributions at each state. Only sign and magnitude interact differently. A state-specific loss with advance knowledge of where the conflict is can win in both.

A second diagnostic grants the updater a fixed current score at the population decision boundary. It asks only whether one fresh projected update points in the correct direction for the disputed state, averaging ties at one half. This is a specific boundary, with no optimization over possible boundaries. Each group uses one fresh complete row from each state. Sixteen groups provide 48 rows or 96 action labels. The direct local rule uses the rows at the disputed state only.

| Independent Groups | Raw | Proposed | Local Mean | Mirror Proposed | Mirror Local Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 47.39% | 49.30% | 50.00% | 50.18% | 50.00% |
| 4 | 49.48% | 50.02% | 54.34% | 49.76% | 54.63% |
| 16 | 49.77% | 50.60% | 59.05% | 49.29% | 59.75% |

The proposed one-group statistic has mean 7/920 and standard deviation 1.57228 in the favorable law. A mean equal to one standard error would require 42,702 independent groups for this statistic. The local mean needs 269 groups to reach the same signal-to-noise ratio. These numbers describe signal strength at a fixed point in score space. They do not lower-bound the sample requirement of another learner or measure a completed neural training run.

## Decision and a Conditional Next Test

This was a mathematical opportunity check. The witnesses were constructed after deriving the conditions. No claims of independent held-out performance follow. Stop here unless a task supplies complete rows, several meaningful gap magnitudes, and evidence that their relationship to the sign persists on new states. In particular the three-magnitude construction alone is a poor reason for a new training run.

If such a task arises, first estimate the decision boundary signal and its variance from a separately allocated development stream. At the planned update budget require evidence that the signal can resolve a decision within the available calls. A possible threshold for a single diagnostic is a projected mean of at least two standard errors at that budget. A paired direction and magnitude shuffle should remove the effect. Predefine a useful margin and a severe loss threshold in task units. Do not use deployment outcomes to select thresholds.

A later neural comparison would need the original Huber procedure, fixed advantage learning at several coefficients including zero, the raw target-only scale transformation, both ablations from the proof, and a direct empirical control. Compare fixed schedules chosen separately on development using the same grid of periods, including 1, 14, and 100, and the same fixed last or nine-weight readout. Include the factory configuration separately. Charge learning-rate and readout selection, legal reductions, and runtime. Count steps and simulator calls in addition to wall time. Evaluate at two budgets and on new states and changed dynamics with paired regressions, including severe losses. These examples alone give little reason to run that comparison.

## Independent Reproduction

The [standalone script](witness.py) uses rational arithmetic for means, the fixed point, and integer convolution masses. It compares the gap decomposition to the original interval rule, solves the linear system in the observed active region, and substitutes the result into the full nonlinear map. It checks the first updates, the reversal, and control identities. The observations are generated from the laws in the [proof](proof.md), with no external data. The [unit tests](test_witness.py) independently check stale and fresh updates, the symmetry between worlds, and finite sign counts. The full command checks the [numerical summary](../../../../measurements/samples.md) (`checks.txt`) in memory. Run both in this directory with the standard library of Python 3.11 or later.

```sh
python3 -BS test_witness.py
python3 -BS witness.py
```
