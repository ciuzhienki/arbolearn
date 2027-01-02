# Can Rejoining Complete Paths Beat Flat?

On the [Arena development cases](../arena/protocol.md), altering Flat only when a new path strictly improves the best observed return cannot reach the 0.005 mean gain threshold. This retrospective check uses algebra, two previously reported development means, and small synthetic tasks. It opens no trajectories or seeds. There is no new panel.

Run the standard library examples from this directory.

```sh
python3 -BS screen.py
python3 -BS proof.py
python3 -BS -m unittest discover -s .
```

## The Information and Work Contract

Consider one player, deterministic rewards and dynamics, full observations, unit discount, and five actions in sequence. A state key must include everything that determines legal futures, including the model instance and remaining horizon. Match exact states at equal depths. A partial observation, a similar forecast, or a coincident reward is insufficient. Sampling a different outcome of the same transition violates this contract. The [reducer](screen.py) rejects observed conflicts. Agreement in a finite trace cannot establish the Markov property.

Flat spreads 14 complete trajectories across six forced first actions. Give two trials to each, then give one more to each of two distinct uniformly chosen actions. Charge 70 transitions and 71 predictions including the initial one. With deterministic root reuse, charge six first transitions once and run four more layers with 16 trajectories each. Four distinct actions receive a third trial. Charge the identical 70 transitions and 71 predictions. Both schedules pay for every later duplicate. Give the same schedule to all readouts. Differences between 14 and 16 include allocation and reuse.

A batched implementation could group lanes by state at each depth and reduce observed edges in reverse depth order. Charge key validation, sorting, random draws, storage, and reductions separately in any timing study. There is no timing or accelerator result here. [Monte-Carlo Graph Search](https://proceedings.mlr.press/v129/leurent20a.html) studies graph-based planning. This check freezes the sampled paths and changes their interpretation. It uses none of that paper's regret guarantees.

## Three Ways to Use the Same Evidence

For each first action a, compute its mean sampled return Fₐ, best sampled return Pₐ, and best return Dₐ over all legally joined paths. For D work backward from terminal continuation zero. Take the maximum of reward plus successor value over observed edges at each state. Every suffix starts in the exact state reached by its prefix, so induction gives a legal trajectory for each maximum. All sampled trajectories remain available. Hence Fₐ ≤ Pₐ ≤ Dₐ ≤ Q*ₐ under the supplied model.

Break ties by lowest index for F and P. Retain P's winner when it also maximizes D. Otherwise take the first maximum of D. The comparison of P with F measures the change of objective. Comparing D with P isolates state reuse. An optimistic filter for future work can retain every action with Dₐ ≥ max P and allow free fallback to F's winner. This covers every maximizing decision from scores between P and D. With true offline labels, the best retained label bounds potential gain from above.

A separate control requires a known return ceiling U. Keep F's winner unless a legal path reaches U and F's winner has no such witness in the observed graph. Then choose D's winner. Under a correct model the switch can only improve or preserve true value. Under a faulty model it can hurt. Supply U from the problem specification. A sampled maximum supplies no certificate.

## A Stopping Rule

Lights pays only on the final edge. Every recombined return is already the return of a sampled trajectory ending on that edge. Thus max D = max P for any proposal under either Arena model. Joining paths can transfer a tie to another root action. Retaining the original winner leaves the action unchanged. With a fresh index tie break a different decision could reflect that transfer alone.

Restrict attention to changes to the original 14-trajectory Flat decision **only when max D > max P**, on its exact paths. These leave all Lights decisions fixed. In [development at 70 transitions](../../../../measurements/samples.md) (`../arena/quality.tsv`), 128 decisions per task each use units of 1/512. Multiplying the reported Flat regrets of 0.0063476562 and 0.0136108398 by 65,536 and rounding recovers 416 units for Aim and 892 for Lights. Ten decimal places suffice to identify each integer uniquely. A pooled 0.005 improvement requires at least 656 units. Even perfect Aim decisions save only 416. Stop this route.

Choosing D directly can still change Lights decisions relative to Flat. D retains P's winner there, so the entire change comes from switching the objective from mean to maximum. For D to beat Flat by the required amount on these paths, at least 240 units must come from Lights. The 416 limit concerns Aim relative to Flat. P may have a different regret.

With a public ceiling of zero, Aim cannot produce a witness because every step costs at least one. A switch requiring both a new global best and a zero witness never fires on either task. The ceiling control by itself can still change Lights decisions using an already sampled terminal score. The strict result does not cover that control, a different trajectory generator, unrestricted changes from means to maxima, or other samples.

## Two Finite Examples

[Exact calculations](proof.py) compare independent uniform continuation draws with systematic sampling from the same uniform prior. At each state use a fresh uniform offset in one stratum for equally spaced points on the unit interval. Randomly permute assignments to lanes. Use independent draws across states and depths. All six actions at a state lead to the same next state. Keep the branches of different first actions separate. The two decisions after the root each have one hidden matching action where specified. The final two steps always pay zero. Unspecified rewards are zero. Every stage still costs one transition and prediction per active lane.

- In Gate five safe branches pay −30. Branch B pays −40 for each miss. The optimal return is zero.
- In Trap branch A pays −55 for missing at the first gate. B pays −40 initially and −70 per miss. Four other branches pay −200. A is optimal at zero.

For either schedule n is two or three per branch. With n trials on B, let h be the probability of observing a match at one gate. Independent draws give h = 1 − (5/6)ⁿ. Systematic draws give h = n/6. Observing both matches somewhere has probability h². Observing both on one path has probability 1 − (35/36)ⁿ or n/36 respectively. In Gate the mean picks B only with more than 5n/4 matches in total. In Trap the mean picks B only when A misses throughout and B always matches. Maxima can pick B whenever A misses throughout and the respective evidence reveals both B matches.

The examples use the same 1/512 units as Arena. Probabilities average over all assignments of extra trials. The independent rows use the original Flat schedule on synthetic tasks. Those probabilities are rounded. The other rows use 16 trajectories with systematic draws, where at most one hit per gate makes mean success in Gate impossible.

| Trials and Proposal | Task | Mean | Path Maximum | Graph Maximum | Ceiling Control |
| --- | --- | ---: | ---: | ---: | ---: |
| 14 independent | Gate success | 0.01370 | 0.06354 | 0.12141 | 0.12141 |
| 14 independent | Trap error | 0.00034 | 0.04181 | 0.08006 | 0.00034 |
| 16 systematic | Gate success | 0 | 2/27 | 11/54 | 11/54 |
| 16 systematic | Trap error | 0 | 67/1620 | 37/324 | 0 |

Gate gains 30 units per correction. Trap loses 40 per error. Both exceed the [paired threshold](../arena/protocol.md) of 26. With 16 systematic trials, switching from P to D changes expected return by +3.89 units in Gate and −2.91 in Trap.

Correct models give the table above. For a model mismatch, leave every observation of Gate intact but charge B an extra 80 in the real environment. The same ceiling switch now loses 50 each time it fires. The [tests](test_splice.py) independently enumerate ticket outcomes, lane assignments, and extra trials, and check the state joins. These examples give no estimate of how frequently useful joins occur in other tasks.
