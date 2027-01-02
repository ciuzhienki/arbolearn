# Can Sharing Future Outcomes Improve a Search Decision?

**Keep the variance result. Defer a wider search trial with uniform proposals.** In a frozen 32-step particle batch, averaging incoming weights at equivalent public states reduced the squared error of the estimated action difference in all 54 matched comparisons. With reliable cues the primary candidate still incurred 4.51% more regret than direct simulation. When sampling the target policy directly, averaging cut the error by 37.6% but gave exactly the same expected payoff in every cell.

The [protocol](protocol.md) tests a possible backup for [particle tree search](https://arxiv.org/pdf/2605.08982v4#page=5). Both root modes get an independent trajectory. A fixed policy table covers all later decisions. This isolates one batch with stochastic outcomes. It leaves expansion, retrospective correction, history weights, and repeated improvement outside the test. The [existing path reference](../paths/README.md) studies the paper's update with deterministic evaluations.

The [implementation of twice sequential search](https://github.com/joeryjoery/tsmcts/blob/da129a713a02f20cd9f423f54ad202ba3aed1cb4/smz/sh_smcts.py#L244-L276) can reuse a first transition for multiple inner trajectories. Those paths have different dependencies from the independent requests here. Our method keeps every sampled transition, without parent draws, pruning, or extra model calls.

## What Is Being Shared?

Choose an initial binary mode before observing a noisy cue Y about a hidden type. At each of 32 steps propose a mode. A random update may change the current mode X to the proposed one. The final mode earns one if it matches the type. Only the simulator and scorer know the latent type and environment probabilities.

The target continuation follows the cue with probability 3/4. A proposal follows it with probability q. **Path** multiplies the terminal payoff by the product of target to proposal ratios. **Pool** averages the incoming vector of weights for the two roots whenever the paths share time, cue, and mode. It applies the next ratio only afterward. The [finite proof](identity.md) uses permutations of compatible suffixes. This implements a known state marginal importance estimator through an empirical table with weighted rows. It is different from conditioning each row on the sampled action first.

The raw training label estimates the difference in success probability between starting at one and zero. We measure its mean squared error (MSE). No learner was trained. For deployment choose the higher estimate, break ties evenly, and evaluate the chosen root with fresh hidden type, cue, and transitions under the target policy. Regret is the difference from the better initial mode for that continuation.

## Reliable Cues

Each row averages six equally weighted environments with cue accuracy 3/4. The primary candidate is Pool at q of 1/2. Direct sampling uses q of 3/4. The [full table](../../../../measurements/samples.md) (`summary.tsv`) includes the intermediate proposal and both adverse cue channels.

| Proposal | Backup | Label MSE | Tie Probability | Success | Regret |
|---|---|---|---|---|---|
| Uniform | Path | 1615.945 | 0.2803 | 0.582116 | 0.022097 |
| Uniform | Pool | 1053.931 | 0.3398 | 0.582133 | 0.022080 |
| Uniform | Single | 0.4912 | 0.5099 | 0.582054 | 0.022159 |
| Uniform | Present | 0.3007 | 0.7004 | 0.582054 | 0.022159 |
| Direct | Path | 0.4766 | 0.5205 | 0.583085 | 0.021128 |
| Direct | Pool | 0.2973 | 0.6997 | 0.583085 | 0.021128 |
| Direct | Table | 0.0029684 | 0.2951 | 0.582983 | 0.021230 |
| Direct with shared inputs | Common | 0.1335 | 0.8635 | 0.583085 | 0.021128 |

With uniform proposals the second moment of one likelihood factor is 1.25. A path product has second moment `1.25³²`, about 1,262. Even a 34.8% MSE reduction left the label very noisy. Greedy regret fell in four cells and rose in two. The candidate missed both thresholds against the strongest other fixed choices. Table at direct sampling minimized MSE. Direct Path, Pool, Single, and Present tied for lowest regret. Common requires control of simulator randomness and lies outside this ranking.

**Table's small MSE needs care.** It gives missing actions zero contribution. Before a meeting only one action is seen per key. Multiplying by its target probability repeatedly shrinks values toward zero. Predicting zero everywhere would give MSE 0.00296847, almost the same. At type probability 3/8 and update rates 1/64 and 8/64, the true difference is −0.087310. Direct Table has bias +0.087308. The summary averages signed bias to zero by symmetry. Inspect individual cells before interpreting it.

## Why the Choice Can Stay the Same

**Single** normalizes each Path estimate by its final mass. With one path per root it simply uses the observed outcome. **Present** renormalizes the Table policy among observed actions. Its estimated difference agrees with normalizing Pool by root. If paths meet they assign equal normalized value to both roots. Otherwise each root has just one outcome.

At direct sampling, Path and Pool differences D lie in `{−1, 0, 1}`. A meeting before an action makes the Pool difference zero. With fair ties the chance of choosing one is exactly `(1 + E[D])/2`. Their equal means force equal deployment returns whatever their variances. This explanation depends on the narrow batch and binary payoff. A [two-path counterexample](limits.md#lower-error-can-increase-regret) gives worse decisions with lower variance.

For uninformative and reversed cues, the primary regret was respectively 0.016604 and 0.021810. The best fixed alternative on each channel, chosen in hindsight, was direct Table at 0.016454 and 0.020586. No signal regime rescued the primary proposal. Revisit sharing when several independently fixed policies must reuse the same trajectories, or wider batches can separate learning gains from greedy choices. Keep direct execution and action-conditioned empirical tables as controls.

## Reproduction

Every independent method uses two root queries and 64 random transitions, proposal draws, and policy lookups. One backward pass takes one reduction per layer over the recorded rows. The forward reference carries one coefficient per root per trajectory. No service times or hardware gains were measured.

The [integer recursion](screen.py) propagates two signed coefficients and their products. For a decision it counts the excess of cue-following actions on the second path until the first meeting for grouped estimates. At that point all later mass shares the sign of the incoming sum. A zero payoff on both paths still ties. An independent [reverse recursion](audit.py) checks the moments and outcomes of all 288 rows as exact fractions before rounding. The [tests](test_relink.py) also enumerate short ordered histories and all 24 assignments of a small batch.

Run from the repository root with Python 3.11 or newer.

```sh
d=crates/bench/compare/compute/parallel/relink
python3 -BS "$d/test_relink.py"
python3 -BS "$d/screen.py" | cmp - "$d/summary.tsv"
python3 -BS "$d/screen.py" --cells
python3 -BS "$d/audit.py"
```

The protocol SHA-256 before calculation was `af2858a0201fc36868586e681a6fcb8393ac8357da74018228cb4941fb59311f`. The output headers give cue accuracy in quarters, type and proposal probabilities in eighths, and both update rates in units of 1/64.
