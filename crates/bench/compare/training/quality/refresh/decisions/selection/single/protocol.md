# Can One Network Keep the Averaged Policy?

Freeze collection, readouts, and scoring before training. The [checkpoint study](../protocol.md) motivates this test. Development uses replay 3577001 and initialization 3687001. Its 18 sets of predictions per task must match the two original period-28 arms exactly at the shared steps.

## Samples and Training

Use two fresh panels of 128 pairs. Pick four distinct bases on a grid of 10,000 from 100 billion inclusive to 900 billion exclusive. Add offsets 1 through 128. Hash the seed file locally and keep it separate until both collections finish. Inspect only status and throughput during collection. No external custodian participates.

For each pair and task, run Huber and the ranking auxiliary on the same complete shuffled sweeps and initialization. Each fit uses Double DQN for 1,536 steps with one target copy every 28 steps, width 127, learning rate 0.004, and discount 0.95. Retain online predictions for all legal actions and all live states. No extra simulator transitions or validation labels enter the readouts. Prediction and offline refitting cost extra work.

## Readouts

Keep the final model. Use nine checkpoints evenly spaced by 128 updates ending at 1,536. Repeat with spacing 140, ending at the same step. The latter fixes target age at 24 and starts at 416 instead of 512. It also changes how much earlier training contributes. Reuse the same trajectory for both schedules.

- `teacher` averages the nine predictions for each legal action in double precision.
- `weights` averages the nine exported parameter vectors in double precision, then rounds once to single precision.
- `head` starts with those averaged weights. Keep the encoder fixed. For each physical action, use every live state where it is legal. Fit a linear correction to teacher minus student scores with ridge penalty 1e-6 on all coefficients, including the intercept. Append a constant to the 127 rectified activations of the rounded encoder, evaluated in double precision. Add the correction to the single output column and bias, then round to single precision.
- `partial` repeats the correction after withholding every live row whose zero-based index modulo three equals the replay seed modulo three. Those states still participate in the original training. Only the correction loses access to their teacher labels.

Evaluate every single network on the original CPU inference path. Store all predictions in the original legal order and use first-max ties. Recover the teacher from archived scores. For every readout, measure disagreement with its teacher on all states and separately on the withheld rows. Count exact matches of the whole greedy policy. Report score errors and exact 256-step discounted returns from all live starts and from reset. Use the true model only in the offline evaluation.

## Primary Tests

At stride 128 and with Huber, compare `teacher`, `weights`, and `head` to `final` on each task. Use paired differences in uniform-start return across the 256 seeds. For these nine contrasts use normal two-sided intervals with a Bonferroni adjustment at family error 5%. Require a positive lower bound and positive means on both panels to claim improvement. Count return differences of at most 1e-10 in absolute value as ties. All other comparisons are descriptive. Report every deviation from the teacher, even where a policy switch leaves the return unchanged. Zero observed disagreements gives no population guarantee.

The fixed tasks fit in small tables. A cached action table also needs only one lookup at deployment. The single-network comparison concerns forward passes on uncached observations. It makes no latency or memory advantage claim over table lookup.
