# Packet Size with Learned Dynamics

Narrowing the last packet under a node ceiling reduced disagreements with serial search from **1,065 to 80** on 6,144 cluster decisions. The planner used the same number of predictions at every root. Only two of the twelve task, observation, and width combinations showed a return gain beyond two standard errors in both panels. Both used four visits per packet on CartPole, with either short history or full observations.

The distinction matters on Pendulum. With short history and width four, the change reduced disagreement with serial search from 69 to 8 on the last panel. The mean real return fell by 52.29 points, with a standard error of 78.20. One start lost more than 1,526 points. Better agreement with a planner that uses the same learned model can coexist with a worse policy.

A [paired replay](readout/fork/README.md) separates the first switch from the later policy. In a [follow-up with two new transition streams](validation/README.md), requiring both streams to confirm a positive model gain reduced losses from 980 to 524, but also cut wins from 2,614 to 1,712. The mean return fell in seven of eight task, width, and panel comparisons. Even when the first choice stays fixed, later decisions in the same [cluster](readout/fork/states/README.md) can reverse an apparent improvement.

## Search and Deployment

The [protocol](protocol.md) repeats the [32-cluster study](../budgets.md) with two new panels. In each block a uniform policy collects 4,096 transitions. For each view, the [Rust experiment](../aggregation.rs) standardizes the observations, fits 32 centers, and counts transitions between clusters for the actions observed there. Position uses only current positions. History adds displacement since the previous observation, with zero displacement on reset. Full adds measured velocity to position.

The [planner](../packets.rs) starts with values from three sweeps of the learned model at discount 0.97. Sequential halving requests 128 visits at each of 32 roots in one batch. It uses uniform priors, zero root noise, and sends blocked visits back to the root. The tables below use a ceiling of 33 nodes including the root. Serial requests one visit at a time. The other schedules request two or four.

Original uses the previous packet limit. Fixed is the current [model planner](../../../../../../src/search/model/_driver.rs). On a fresh search with the previous requests drained, Fixed restricts each parallel packet to the free node count, with a minimum of one visit. Even a full tree can reuse a known terminal. This change leaves the shared driver alone. The [earlier experiment](../../auxiliary/packets/ceiling/README.md) changed the shared limit and used a simulator.

The planner builds one action table per fitted model and schedule. Deployment looks up the assigned cluster's action on each real step. Cart denotes CartPole with a 500-step limit. Pendulum allows three torques for 200 steps. Both tasks report undiscounted episode returns. All 384 serial or uncapped control rows were byte-identical across builds.

## Paired Returns

Each row compares Fixed minus Original on 256 paired starts. The mean and standard error use eight block means, each from 32 starts. Wins and Losses count strictly higher and lower returns. Worst gives the smallest individual change. In the Holdout row, Gain or Loss requires a change beyond two standard errors in the same direction in **both** panels. No means the contrast missed that descriptive threshold. The screen makes no correction for multiple comparisons.

| Task | View | Width | Panel | Return ± SE | Wins | Losses | Worst | Both Panels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart | Position | 2 | Confirmation | +0.191 ± 0.565 | 14 | 7 | -36.00 | - |
| Cart | Position | 2 | Holdout | -0.129 ± 0.856 | 17 | 35 | -22.00 | No |
| Cart | Position | 4 | Confirmation | -2.527 ± 2.144 | 55 | 90 | -37.00 | - |
| Cart | Position | 4 | Holdout | -0.012 ± 1.625 | 85 | 68 | -41.00 | No |
| Cart | History | 2 | Confirmation | -1.133 ± 2.034 | 37 | 34 | -30.00 | - |
| Cart | History | 2 | Holdout | +5.766 ± 5.743 | 111 | 25 | -39.00 | No |
| Cart | History | 4 | Confirmation | +23.754 ± 10.616 | 255 | 0 | +0.00 | - |
| Cart | History | 4 | Holdout | +21.539 ± 8.126 | 243 | 6 | -3.00 | Gain |
| Cart | Full | 2 | Confirmation | +5.926 ± 2.172 | 116 | 8 | -17.00 | - |
| Cart | Full | 2 | Holdout | +7.633 ± 5.150 | 96 | 29 | -33.00 | No |
| Cart | Full | 4 | Confirmation | +29.707 ± 7.025 | 233 | 6 | -3.00 | - |
| Cart | Full | 4 | Holdout | +51.227 ± 4.661 | 256 | 0 | +4.00 | Gain |
| Pendulum | Position | 2 | Confirmation | -17.403 ± 17.499 | 100 | 124 | -888.69 | - |
| Pendulum | Position | 2 | Holdout | +25.939 ± 17.217 | 139 | 105 | -847.37 | No |
| Pendulum | Position | 4 | Confirmation | +21.764 ± 20.494 | 125 | 125 | -766.72 | - |
| Pendulum | Position | 4 | Holdout | +83.868 ± 38.444 | 148 | 100 | -1053.30 | No |
| Pendulum | History | 2 | Confirmation | -41.614 ± 32.542 | 66 | 79 | -413.93 | - |
| Pendulum | History | 2 | Holdout | +10.437 ± 9.611 | 76 | 38 | -99.44 | No |
| Pendulum | History | 4 | Confirmation | -29.663 ± 60.186 | 109 | 140 | -674.90 | - |
| Pendulum | History | 4 | Holdout | -52.285 ± 78.202 | 97 | 142 | -1526.20 | No |
| Pendulum | Full | 2 | Confirmation | -13.598 ± 17.448 | 63 | 72 | -418.63 | - |
| Pendulum | Full | 2 | Holdout | -28.405 ± 26.450 | 49 | 56 | -503.51 | No |
| Pendulum | Full | 4 | Confirmation | -14.351 ± 40.907 | 117 | 139 | -795.44 | - |
| Pendulum | Full | 4 | Holdout | +48.342 ± 53.847 | 117 | 117 | -1339.93 | No |

The 6,144 paired comparisons include 2,724 wins, 1,545 losses, and 1,875 ties. Views and widths reuse the same starts. They do not supply independent trials. Even CartPole History at width four lost on six starts in Holdout. The worst Pendulum loss came from History at width four in Holdout, block 0, start 19. The return changed from −9.13 to −1,535.33.

## Decisions and Model Calls

Each cell after Panel gives Original / Fixed. Each row covers 256 roots. Different counts recommendations that disagree with Serial under the same ceiling. Tied counts roots where several actions share the highest visit count. A tie in counts can still lead to a unique decision through the estimated values.

A cluster's action gap is the best action value minus the chosen action value on the learned graph. Both use the same continuation from value iteration with residual at most 10⁻⁹. The search never sees that solution. Fixed Gap weights these gaps by cluster frequency on a separate set of 1,024 observations from the uniform policy. Live Gap uses each deployed policy's actual fraction of decisions in each cluster. The table averages the weighted gaps across the eight blocks.

Visits count completed search paths. Predictions count recurrent model rows. A stochastic action adds a chance node, so expanding the action and later expanding an outcome can cost two predictions. A cached visit can cost none. Calls count recurrent batches across the 32 trees. Each search also pays for one batch of 32 initial evaluations.

| Task | View | Width | Panel | Different | Tied | Fixed Gap | Live Gap | Visits | Predictions | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cart | Position | 2 | Confirmation | 15 / 0 | 218 / 214 | 0.08512 / 0.06204 | 0.07867 / 0.07048 | 9460 / 9464 | 8192 / 8192 | 271 / 271 |
| Cart | Position | 2 | Holdout | 25 / 1 | 207 / 208 | 0.06788 / 0.04286 | 0.05651 / 0.03945 | 9628 / 9627 | 8174 / 8174 | 285 / 290 |
| Cart | Position | 4 | Confirmation | 50 / 16 | 155 / 213 | 0.08098 / 0.05619 | 0.06909 / 0.05997 | 9447 / 9455 | 8192 / 8192 | 155 / 160 |
| Cart | Position | 4 | Holdout | 54 / 11 | 128 / 208 | 0.08506 / 0.04047 | 0.08048 / 0.04060 | 9613 / 9623 | 8174 / 8174 | 176 / 184 |
| Cart | History | 2 | Confirmation | 22 / 0 | 207 / 211 | 0.10385 / 0.06778 | 0.09053 / 0.06968 | 8949 / 8945 | 8192 / 8192 | 225 / 228 |
| Cart | History | 2 | Holdout | 29 / 0 | 210 / 219 | 0.10071 / 0.04253 | 0.08945 / 0.03909 | 9086 / 9077 | 8185 / 8185 | 243 / 244 |
| Cart | History | 4 | Confirmation | 90 / 3 | 50 / 210 | 0.16330 / 0.06951 | 0.21397 / 0.07328 | 8955 / 8944 | 8192 / 8192 | 128 / 136 |
| Cart | History | 4 | Holdout | 93 / 5 | 46 / 218 | 0.15376 / 0.04106 | 0.19690 / 0.03771 | 9082 / 9074 | 8185 / 8185 | 141 / 146 |
| Cart | Full | 2 | Confirmation | 27 / 0 | 204 / 200 | 0.72685 / 0.50198 | 0.79290 / 0.61512 | 9135 / 9139 | 8183 / 8183 | 254 / 253 |
| Cart | Full | 2 | Holdout | 24 / 0 | 215 / 217 | 0.65692 / 0.42041 | 0.49255 / 0.30431 | 9389 / 9387 | 8182 / 8182 | 275 / 273 |
| Cart | Full | 4 | Confirmation | 82 / 4 | 52 / 202 | 1.01531 / 0.50066 | 1.88849 / 0.60048 | 9124 / 9131 | 8183 / 8183 | 150 / 154 |
| Cart | Full | 4 | Holdout | 85 / 6 | 59 / 216 | 1.16530 / 0.44674 | 2.22425 / 0.32493 | 9378 / 9378 | 8182 / 8182 | 169 / 176 |
| Pendulum | Position | 2 | Confirmation | 17 / 3 | 256 / 256 | 0.28073 / 0.27068 | 0.31453 / 0.29028 | 8192 / 8192 | 8192 / 8192 | 136 / 136 |
| Pendulum | Position | 2 | Holdout | 22 / 5 | 256 / 256 | 0.25061 / 0.21011 | 0.21903 / 0.19977 | 8192 / 8192 | 8192 / 8192 | 136 / 136 |
| Pendulum | Position | 4 | Confirmation | 54 / 2 | 184 / 256 | 0.44577 / 0.28492 | 0.45245 / 0.30713 | 8192 / 8192 | 8192 / 8192 | 72 / 72 |
| Pendulum | Position | 4 | Holdout | 48 / 3 | 182 / 256 | 0.28573 / 0.25869 | 0.26024 / 0.23725 | 8192 / 8192 | 8192 / 8192 | 72 / 72 |
| Pendulum | History | 2 | Confirmation | 12 / 1 | 256 / 256 | 1.35090 / 1.39734 | 1.06707 / 1.16010 | 8192 / 8192 | 8192 / 8192 | 140 / 140 |
| Pendulum | History | 2 | Holdout | 12 / 4 | 256 / 256 | 1.29952 / 1.30465 | 0.94044 / 0.92211 | 8192 / 8192 | 8192 / 8192 | 136 / 136 |
| Pendulum | History | 4 | Confirmation | 78 / 1 | 181 / 256 | 1.67996 / 1.39037 | 1.41667 / 1.14719 | 8192 / 8192 | 8192 / 8192 | 73 / 73 |
| Pendulum | History | 4 | Holdout | 69 / 8 | 172 / 256 | 1.41687 / 1.26870 | 1.22363 / 0.94345 | 8192 / 8192 | 8192 / 8192 | 72 / 73 |
| Pendulum | Full | 2 | Confirmation | 10 / 0 | 256 / 256 | 1.50089 / 1.50909 | 1.49450 / 1.35166 | 8192 / 8192 | 8192 / 8192 | 136 / 136 |
| Pendulum | Full | 2 | Holdout | 9 / 0 | 256 / 256 | 1.14289 / 1.15189 | 1.05296 / 0.96826 | 8192 / 8192 | 8192 / 8192 | 137 / 137 |
| Pendulum | Full | 4 | Confirmation | 68 / 3 | 176 / 256 | 1.45409 / 1.50626 | 1.78368 / 1.35666 | 8192 / 8192 | 8192 / 8192 | 72 / 72 |
| Pendulum | Full | 4 | Holdout | 70 / 4 | 183 / 256 | 1.32512 / 1.13014 | 1.20789 / 0.99062 | 8192 / 8192 | 8192 / 8192 | 72 / 72 |

The two builds used 196,520 predictions each. Total calls rose from 3,726 to 3,770. Fitting the packet into the remaining slots sometimes spread the same work over more calls. These counts do not measure latency. Completed visits changed from 209,550 to 209,548.

Comparing the stored action tables directly reveals 1,025 changes. Of these, 1,004 restored agreement with Serial, 19 broke it, and two switched between actions that both differed from Serial. At 917 of the changed roots the total visit count stayed the same. This includes all 455 changes on Pendulum. A [crossed readout](readout/README.md) held one statistic fixed at a time. Changing counts alone reproduced the new action in 785 cases. Changing Q and its scale alone did so in 30. Another 132 required both, and 78 produced a third action on at least one swap.

Fixed Gap fell in 19 of 24 rows and Live Gap fell in 23. Ten of the rows with a lower Live Gap also had a lower mean real return. The learned model discounts the future, merges different observations into a cluster, and estimates dynamics from limited data. A change of policy also changes which clusters the agent visits.

A [four-way replay](readout/fork/README.md) holds the first disagreement or the later policy fixed. Among 934 starts where the model gap shrank and return fell, changing the later policy hurt after either first choice in 654 cases. In 404 cases, the sign of the first action's effect depended on the continuation. These are diagnostic counts on the same trajectories.

For example, in Pendulum Full at width two in Holdout, Live Gap dropped from 1.05296 to 0.96826 while mean return fell by 28.41 points. We can separate the change in gaps from the change in decision frequencies. Within each block let `g` be the gap per cluster and `w` the fraction of decisions there. Here mean averages the two builds and Δ denotes Fixed minus Original. The exact difference is `sum(mean(w) × Δg) + sum(mean(g) × Δw)`. Averaging across blocks gives +0.00410 from action changes and −0.08881 from shifts in frequency. The apparent improvement in this measure came from a change of weights.

## Reproduce

From the repository root, verify the saved evidence and export all paired returns including every loss.

```sh
d=crates/bench/compare/representation/aggregation/packets
python3 -BS "$d/review.py" --readme
python3 -BS "$d/review.py" --pairs > pairs.csv
```

For fresh measurements, place two clean disposable copies of the current sources in sibling directories named `original` and `fixed`. Run the commands below from their parent directory. Only Original reverses the [planner change](planner.patch). Each build has its own target directory. Both keep the shared driver unchanged.

```sh
set -e
d=crates/bench/compare/representation/aggregation/packets
out=$(mktemp -d)
(cd original && patch -R -p1 < "$d/planner.patch")
for version in original fixed
do
    (
        cd "$version"
        export CARGO_TARGET_DIR="$out/build-$version"
        cargo run --locked --release -p arbolearn --example aggregation -- --packets \
            > "$out/$version-confirmation.csv"
        cargo run --locked --release -p arbolearn --example aggregation -- --packets-repeat \
            > "$out/$version-holdout.csv"
    )
done
python3 -BS "fixed/$d/review.py" --raw "$out" --readme
```
