# Fixed Proposal Controls

Freeze these rules before calculating their results. The earlier [race
examples](../race/protocol.md) and their mean outcomes were already public.
This is an analytic comparison on those inputs. No training, tuning,
sampling run, or new positions enter it.

## Information and Budget

Use the five two-action cases Even, Rare, Low, Noise and Tied, every
rate in {2, 8, 16} and every B in {0, 2, 8, 32, 128}. Preserve the
Bernoulli and deterministic return laws. Generate all B continuations
before looking at returns. Each continuation is independent given its
label. A proposal call returns one label from the prior. Apart from
Split, the rules cannot list the menu, query prior probabilities, see
true means or act on unseen labels. The scorer alone uses population
quantities. For positive B charge all B returns. Report the number of
proposal calls, expected distinct labels, and probability of missing
label 1. Index labels from zero. No rule draws Poisson lengths.

- **Group** is the main comparison. Sample B independent labels. Count
  repeats and average their returns. Give label i unnormalized weight
  `count_i exp(rate mean_i)`. This is a sample-based improvement with
  the prior as proposal, as in [Hubert et al., Figure 1](https://proceedings.mlr.press/v139/hubert21a/hubert21a.pdf#page=5).
  We substitute sample means and use no learned dynamics or tree search.
- **Rows** applies the exponential to each scaled return, normalizes
  over rows, and sums by label. This differs from taking the first
  acceptance in Single.
- **Pair** averages a contest over all unordered pairs of distinct
  rows among B independent proposals. Give row i probability
  `(1 + R_i - R_j)/2` against row j and give the remainder to j.
  Integrate this choice out. This control has no tuning parameter and
  ignores the rate. Check whether its mean always moves from the prior toward the
  better action and whether its mean is independent of B for B positive.
- **Twins** draws B/2 independent labels. Give each two fresh returns
  in the same batch, then apply Group to all rows. This trades coverage
  for replication. Accidental repeats also merge.
- **Split** evaluates both known labels B/2 times and uses the exact
  prior in place of the empirical frequencies. This is a stronger
  information model. It makes no proposal calls at positive B.

At zero B use one prior draw for every method. Also report a supplied
prior variant with no draw, matching the two residual conventions of
the [packet comparison](../race/dispersion.md). At positive B both
variants are identical within each method.

## Outputs and Checks

Compute by independent sums over label counts and conditional return
counts, retaining all outcomes. Use the known target proportional to
`p_i exp(rate q_i)`. For one packet let X denote the final mass on label
1 before any final action draw. Report E[X], E[X²], standard deviation,
root mean square error against the target, total variation of the mean,
mean total variation of a packet, expected return under fresh continuation,
regret, probability of an optimal action and of a loss at least 1/2.
Both actions are optimal on Tied. Do not pool overlapping budgets.
Check small cases by direct enumeration of ordered packets, validate
coverage bounds and verify Split independently of its implementation
in the race. Use absolute tolerance 1e-10 for descriptive comparisons.

Count Group wins, ties and losses separately against Batch and Split
on all 60 positive cells for the total variation of the mean and the
root mean square error. Use the 48 unequal-mean cells
for expected return. Use the sampled residual for the primary comparison.
Check the supplied residual separately. Report every crossing across
rates and do not choose a rule per input. Do not infer that lower error
of the averaged policy guarantees smaller error on an individual packet.
A screen on five constructed laws cannot establish improvements in training
or a runtime advantage.

## Continuous Labels

For independent uniform x in [0, 1] and Bernoulli returns of mean x,
evaluate the expected true return of Group, Rows, Pair, and Twins on
the same rates and budgets. Compare to the exact exponential target.
Contrast the limit with deterministic returns equal to x. Check a
second continuous example with Noise laws on equal halves and no
access to the partition. Explain why grouping by identity alone can
leave a persistent preference for a worse mean.
