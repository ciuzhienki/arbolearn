# Should a Parameter Average Also Evaluate the Next State?

**Stop the proposed target correction.** C improved on the direct use of the inference average in two of three modes. None met the [advance criteria](protocol.md#development-and-decision) against Y, the cheaper immediate target at the gradient query. The comparison leaves open whether Y improves on a tuned last iterate in an actual learning task. Retain the current defaults.

This is an analytical calculation on two continuing states with a separate root choice. It measures the consequences of feedback without fitting any networks. The [proof](mechanism.md) distinguishes a real obstruction for slowly changing values from a limitation of averaging after a change. Both the [protocol](protocol.md) and [screen sources](source.sha256) were fixed before computing the grid.

## What Changed?

[Triangle](../triangle/README.md) kept the optimizer and target path fixed while changing the deployed average. [Lag](../lag/README.md) compared the ages of distinct frozen targets. [Instant](../instant/README.md) took an ordinary update with no lag. Here training itself queries y, a mixture of a fast estimate z and its full mean x. The experiment supplies the same information about successor states to every method. The [indistinguishable environments](../twins/README.md) remain a separate limitation on what any update could infer.

X uses x for the target. Y uses y. Half blends both equally. C adjusts their contributions according to the discount. D sets the interpolation coefficient to the discount and uses x for the target. These five methods deploy x. Z takes an immediate update at z. H14 and H100 make periodic copies of z. Soft moves a target toward z by 2/15 each step. Each of these four controls can deploy x or z. The table divides observed mean reward by the known attenuation of the value. All methods see this attenuation. Exact reward means are available only for scoring. The true-value reference has zero error and regret by construction.

## Challenge Results

Every row shows **mean squared value error / expected root regret**. Each mode averages three cells equally. The first two cells use a fixed law at early and late stops. The third reverses the reward mean after 401 steps and uses late stops. An incorrect action loses 0.41 under the fixed law or 0.99 after the reversal. Thus the probability of a wrong action is also the probability of a loss of at least 0.025 relative to optimal play. The [complete calculation](screen.py) separates these probabilities, squared bias, and variance by cell.

| Method | Rate | Rejected Rates of 9 | Persistent (1) | Slow (0.95) | Alternating (−1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| X | 0.5 | 1 | 0.87341 / 0.60157 | 0.77777 / 0.33000 | 0.00044 / <0.00001 |
| Y | 5 | 1 | 0.30040 / 0.09713 | 0.01046 / 0.00001 | 0.00210 / <0.00001 |
| Half | 5 | 1 | 0.90144 / 0.45580 | 0.58808 / 0.33000 | 0.00033 / <0.00001 |
| C | 5 | 1 | 0.71917 / 0.33632 | 0.08221 / <0.00001 | 0.00160 / <0.00001 |
| D | 5 | 1 | 0.71917 / 0.33632 | 0.02490 / <0.00001 | 0.00047 / <0.00001 |
| Z mean | 1 | 3 | 0.81745 / 0.38463 | 0.66211 / 0.33000 | 0.63335 / 0.33000 |
| Z last | 0.5 | 3 | 0.28139 / 0.11300 | 0.01093 / <0.00001 | 0.00063 / <0.00001 |
| H14 mean | 0.5 | 2 | 0.92894 / 0.58235 | 0.81785 / 0.48244 | 0.65193 / 0.33000 |
| H14 last | 0.25 | 2 | 0.76509 / 0.52926 | 0.25389 / 0.05555 | 0.06658 / 0.00491 |
| H100 mean | 1 | 2 | 0.98396 / 0.49101 | 0.91081 / 0.60088 | 0.59516 / 0.33000 |
| H100 last | 0.01 | 2 | 0.97157 / 0.57844 | 0.85033 / 0.60333 | 0.00931 / <0.00001 |
| Soft mean | 1 | 3 | 0.89321 / 0.88859 | 0.78961 / 0.34628 | 0.62832 / 0.33000 |
| Soft last | 1 | 3 | 0.63464 / 0.46683 | 0.08617 / 0.00004 | 0.00259 / <0.00001 |
| Table | n/a | n/a | 0.69129 / 0.32646 | 0.63575 / 0.33000 | 0.63414 / 0.33000 |

The column labels give ρ. The [development calculation](feedback.py) minimized value error at discount 0.95 over modes 1, 0, and −1. The challenge used 0.99. The new middle mode and the changed discount are both known. On the alternating mode, most methods nearly saturate the decision metric. Even though C improved the mean squared error over Y there, no cell gave the required 0.001 reduction in regret. Very small Gaussian tails can round to zero.

### Persistent Mode

Under the fixed law, exit pays 0.58 immediately and entry pays zero followed by a stream worth 1 from the next step. The discounted entry value is 0.99. A reward change calls for a different policy. For this diagnostic exit pays zero and the stream at the late stop is worth −1. The sound decision is then exit.

| Method | Early Error Probability | Late Error Probability | After Reversal | After Reversal with a Known Reset |
| --- | ---: | ---: | ---: | ---: |
| X | 0.999998 | 0.999980 | 0.994653 | 0.732235 |
| C or D | 0.104543 | 0.029475 | 0.963646 | 0.019163 |
| Y | 0.212146 | 0.162164 | 0.139328 | 0.025512 |
| Z mean | 0.330582 | 0.085890 | 0.993059 | 0.378402 |
| Table | 0.078484 | 0.022803 | 0.947326 | 0.005444 |

At equal rates C and D reproduce Z mean on this mode. Their apparent advantage over Z mean comes from choosing rate 5 instead of 1 across development modes. X has low early variance of 0.00653 but squared bias of 0.61841. Y pays early variance of 0.26067 and has squared bias below 0.00015. The last iterate of Z has smaller primary mean squared error than Y but larger primary regret here.

The reset column requires information unavailable to the original learner. Changing only the deployment window can also distort the value. At ρ = 0.95 the post-change mean of the uninterrupted Y trajectory has mean squared error 25.29 after the reversal, compared with 0.0132 for its full mean and 0.0189 when training also resets. All three almost always choose the same correct action. The [second-order form](mechanism.md#other-modes-and-switching) explains why the fast iterate can overshoot while the full mean tracks the change.

## What Would It Cost?

These hypothetical implementations are separate from the scalar covariance calculation.

- Schedule-free SGD needs two persistent weight vectors. The [compact code](https://github.com/facebookresearch/schedule_free/blob/main/schedulefree/sgd_schedulefree.py) stores y and z. With β positive, recover x = (y − (1 − β)z)/β. A model can instead retain x and z and form y for the update. Keeping all three explicitly costs three vectors.
- The [adaptive optimizer](https://github.com/facebookresearch/schedule_free/blob/main/schedulefree/adamw_schedulefree.py) adds a second moment, giving three vectors without optional inner momentum. A first moment takes one more. This optimizer was not evaluated here. Arbolearn's [current Adam](../../../../../burn/src/_adam.rs) with an online model and a separate target has four logical vectors. Maintaining an independent inference average would add a fifth. The [default DQN](../../../../../burn/src/dqn.rs) uses Double, discount 0.99, rate 0.001, hard copies every 100 steps, and unit Huber loss.
- Y needs only one successor model, as does a specialized immediate Z. X and D would need both y and x on a multi-action successor if y selects and x evaluates. C and Half generally need both scores. All rules deploy one model. These counts exclude current-state training, materializing the mixed weights, gradients, activation buffers, replicas, allocation, and rollback copies. Even a compact implementation may require a temporary model. Restoration must preserve clocks, the optimization mode, and all independent state. Export must leave subsequent training unchanged.

The analytical grid tried 81 development combinations across nine training rules. Fifteen combinations crossed the numerical limit. Separate controls shared the same trajectories for both readouts. Challenge evaluation used twelve distinct rule and rate pairs plus Table, each on three modes. The [screen](screen.py) computed 201,525 development recursions including rejected attempts and 47,229 challenge recursions including resets. One run with all cells printed took 0.91 seconds of wall time and 0.90 CPU seconds on logical CPU 8 at nice 15, with peak resident size 15,052 KiB. No training or tuning observations were acquired. None of these times estimate the cost of a neural optimizer.

## Reproduce

Run with Python 3.11 or newer and the standard library. No archive or accelerator is required. [Unit impulses](test_feedback.py) independently reconstruct covariance. The additional [second-order check](audit.py) reproduces 360 fields across 10,584 requested times and checks all nine matched rates on the persistent mode. It covers the five coupled rules and the immediate Z mean. The deployment-only reset is outside that second-order check.

```sh
cd crates/bench/compare/compute/history/feedback
sha256sum -c protocol.sha256 source.sha256
python3 -BS test_feedback.py
python3 -BS screen.py --cells
python3 -BS audit.py
```
