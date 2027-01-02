# Shorter Dependencies for Long Forecasts

**Measure a block implementation on hardware.** In a two-state model over 2,048 steps, four Newton corrections after a prior pass preserved every greedy decision in a blind comparison. The solver takes six passes and 147 idealized dependency stages. A separate check certified the whole output at the requested tolerances. Running it after the solver adds 2,048 serial layers for a total of 2,195. Serial backward induction takes one pass and 2,048 stages. The parallel opportunity comes from doing **more total work** in independent blocks.

This [registered comparison](protocol.md) concerns the raw reverse KL recursion on a given forecast. The same forecast supports prior evaluation, exact greedy optimization, and several ways to solve for the recursive policy. The result cannot establish a faster search or a new play default. Generating a tree by visits, predicting the model, and evaluating a policy after sampling it are separate questions.

## How the Split Worked

[Development](task.md) used maintenance and capacity forecasts. We fixed [the schedules](../../../../measurements/samples.md) (`selected.tsv`) after 32 labels, before 64 validation labels. We opened a [new alternating task](held.md) and 256 blind labels after validation. It reverses the sign of the effect that a change of state has on the next state. Rewards and priors also change, so a result on this task cannot isolate the sign effect.

Each label covers both prices on every available family. A single miss anywhere fails that label. The [matrix](../../../../measurements/samples.md) (`tables/matrix.tsv`) includes both tasks in the earlier panels and all three in the blind panel. The eight 2,048-step schedules passed on all earlier labels. The first four columns of results below come from the [work counts](../../../../measurements/samples.md) (`tables/costs.tsv`) and [accuracy checks](../../../../measurements/samples.md) (`tables/outcomes.tsv`). Measured and proof-only failures are disjoint counts of **blind labels**. The root losses count **individual blind settings** exceeding a loss of 0.0001 among 1,536 settings.

| Target and Rule | Passes | Stages | Measured | Proof Only | Root Losses | Largest Root Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict Newton | 6 | 147 | 0 | 0 | 0 | 1.77 × 10⁻⁷ |
| Strict Posterior | 9 | 222 | 118 | 61 | 0 | 3.50 × 10⁻⁵ |
| Strict Midpoint | 12 | 371 | 183 | 18 | 0 | 4.22 × 10⁻⁵ |
| Strict Jacobi | 14 | 927 | 0 | 3 | 0 | 5.08 × 10⁻⁶ |
| Return Newton | 4 | 121 | 0 | 2 | 142 | 0.00109 |
| Return Posterior | 6 | 147 | 0 | 10 | 148 | 0.00393 |
| Return Midpoint | 7 | 214 | 0 | 166 | 512 | 0.01666 |
| Return Jacobi | 8 | 537 | 0 | 0 | 172 | 0.00645 |

Strict Newton and Return Jacobi met both structural limits and every quality check for their respective targets. The simultaneous upper limit on the label failure probability is **2.383%** rounded up for each, conditional on these families. The 24 failure bounds and 24 paired intervals each have their own nominal family error of 5%. At 128 steps every selection needed more than half the serial depth. At 512 steps every eligible selection missed at least one label on quality or proof. All failures of the return target at all horizons came from inconclusive certificates. No measured conditional execution error exceeded the return limit. The return opportunity at 2,048 needs no derivative. A zero failure count on a schedule that spends the entire serial depth is weak evidence for parallelism.

### What the Return Test Misses

For Strict Newton the mean change in initial return was −1.17 × 10⁻¹⁰. The simultaneous paired interval was [−5.81 × 10⁻¹⁰, 1.64 × 10⁻¹²]. Label 42 contributes 98.8% of the net difference. Drawing a single influential label repeatedly offers limited information about unseen tails. The largest conditional loss was 3.74 × 10⁻⁷ rounded up. Among the [extreme cases](../../../../measurements/samples.md) (`tables/extreme.tsv`), label 42 in capacity at price 1/64 had this loss in state one at time 581. The maximum probability error was 1.54 × 10⁻⁶ and the largest error in a predicted value was 0.0000363 rounded up.

Return Jacobi had mean −0.0000937 with interval [−0.000142, −0.0000532]. It changed ten greedy actions. Its worst conditional loss was 0.00748, well within the registered limit 0.2048. That limit gives considerable room for error at a single remaining step. Report the worst conditional error divided by remaining steps as well. It reached 4.69 × 10⁻⁶ for this schedule. Neither gain in return nor agreement of the initial action proves fidelity to a specified policy.

The cheaper Return Newton schedule uses two corrections of length 16, compared with four of length eight for Strict Newton. On maintenance at price 1/64, labels 141 and 184 had execution bounds of 0.2205 and 0.2333. The observed conditional errors reached only 0.00253 and 0.00785. Both count as failures. The more expensive strict schedule also meets the numerical return tolerance. It cannot replace the cheaper schedule in its registered test.

On the [family breakdown](../../../../measurements/samples.md) (`tables/families.tsv`), all 179 Strict Posterior misses (118 measured and 61 proof only) at 2,048 came from the new task at price 1/4. The other five settings passed. A derivative can help here. This experiment cannot show that every derivative-free schedule fails or that one rule is superior with the same amount of arithmetic. In particular the tests separately selected initializations, strides, and numbers of corrections.

### Which Policy Is Worth Solving?

The [controls](../../../../measurements/samples.md) (`tables/controls.tsv`) evaluate each policy on the same transition law. For maintenance at 2,048 and price 1/64, the immediate greedy policy earned −203.99 on average and the serial posterior earned 144.09. Dynamic programming without regularization earned 159.70. In the new family at price 1/4 the immediate rule earned 1,152.05, beating the serial posterior at 1,027.54. A more accurate solution of the specified recursion need not improve the raw reward.

The column `immediate` chooses the largest reward. `myopic` uses a posterior for that reward with zero continuation. `reversals` counts individual time and state decisions whose greedy action changes with a serial continuation. `root`, `greedy_delta` and `mode_delta` all subtract the **executed serial stochastic policy** at the initial distribution. `regret` subtracts execution from the raw optimum. Conditional gains and losses use the stored serial values. The serial controls give the largest discrepancy between these values and re-execution. An extreme case's loss time and state locate its largest conditional loss, even in rows sorted by a different criterion. A dash denotes no loss.

## Cost and Accuracy Checks

The [block method](method.md) never asks for another model prediction. One forecast supplies 4H action rows. Each readout visits both states at every time. The [checker](verify.md) rounds each proof cutoff inward by one representable step. It adds H serial layers and pays for the entire table, including unreachable states. It is separate from the ideal solve depth. The [signed](../payoff/scan.md), weighted, plain and readout columns are floating-point diagnostics of the junction errors. They have no authority over the proof from the actual deployment probabilities.

The [cost table](../../../../measurements/samples.md) (`tables/costs.tsv`) separates the input of 96H bytes. Additional live vector elements in the prepared serial path use 128H bytes of coefficients and 64H bytes of decisions. The block readout uses 64H for decisions, 16H for compensation, and 16H for differences and residuals. An upper allowance of 128M bytes covers the M boundaries, temporary maps, offsets and the geometric series of reduced maps and scan outputs. At each of the two scans there are fewer than 2M entries per sequence of levels. These are logical array sizes. They exclude capacity slack, stack frames, the independent controls, the verifier, and runtime buffers.

On the four-core AArch64 host the three collection stages took 125.19, 2.97 and 17.76 seconds, with 436.33, 10.42 and 61.95 CPU seconds respectively. Largest individual child resident sets were 23,672, 24,976 and 24,552 KiB. These figures include reference solves, execution, proofs, and writing observations. No per-method latency was measured. At 2,048 the strict winner pays 10,240 paired posterior evaluations, 16,384 derivative weights and 4,096 prior rows. A deployment that needs the certificate has to pay for that too.

A [port check](../../../../measurements/samples.md) (`tables/ports.tsv`) repeated only the first blind label. All fields of the 18 model summaries agreed. On 132 schedules, the counts of changed greedy actions and both qualification flags agreed. The largest absolute change of a root difference was 3.27 × 10⁻¹³. Seven loss times and two state indices changed. The summaries cannot certify identical per-state outputs across architectures.

We independently selected the development winners, reconstructed the work and failure counts, inverted the binomial tails and checked the bootstrap by summing integer label multiplicities and sorting every replicate. All 48 endpoints agreed at the displayed precision. The [complete-panel reader](review.py) checks missing inputs, controls, cost identities, both gates, and the [committed aggregate grid](tables/grid.sha256). It does not solve the model or infer correctness from a small residual alone.

## Repeat the Study

Use Python 3.11 or later with its standard library and Rust supporting edition 2024. The original host used Rust 1.101.0, Linux AArch64, with an x86-64 repeat. Compile the first two panels without access to the third generator. The following commands write fresh output outside Git. Use an empty working directory for each collection. Check the [failure procedure](collection.md) before collecting a partial panel.

```sh
set -eu
d=crates/bench/compare/compute/parallel/horizons
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/forecasts.XXXXXXXX")
(cd "$d" && sha256sum --quiet --strict -c development.sha256 selection.sha256 preblind.sha256 reveal.sha256)
build_forecast_worker() {
  rustc --edition=2024 -Dwarnings -Copt-level=3 -Ccodegen-units=1 \
    -Cstrip=symbols -Cdebug-assertions=no -Coverflow-checks=yes "$@" "$d/worker.rs" -o "$w/worker"
}
build_forecast_worker
mkdir "$w/development" "$w/validation" "$w/blind"
python3 -BS "$d/design.py" inputs development > "$w/requests"
"$w/worker" "$w/development" < "$w/requests"
python3 -BS "$d/design.py" select "$w/development" > "$w/picks.tsv"
cmp "$d/selected.tsv" "$w/picks.tsv"
python3 -BS "$d/design.py" inputs validation --selection "$w/picks.tsv" > "$w/requests"
"$w/worker" "$w/validation" < "$w/requests"
build_forecast_worker --cfg reveal
python3 -BS "$d/design.py" inputs blind --selection "$w/picks.tsv" > "$w/requests"
"$w/worker" "$w/blind" < "$w/requests"
```

For the port check build the last version on x86-64. Generate the blind requests again with `--lower 0 --upper 1`. Feed them to that worker and place its two tables in `$w/x86` next to the three complete panel directories. Run `python3 -BS "$d/review.py" --records "$w" --output "$w/reports"`. The full development grid appears in the new directory. Splitting the requests at label boundaries with `--lower` and `--upper` is equivalent if rows are joined in order under one header. Do not combine different hosts within a panel.

For offline review of the measured data use `scripts/test/compute horizons` after importing [the group](../../../../measurements/README.md). This checks all eight stored files. A fresh collection can differ in the last bits on another platform. Keep the new tables separate from the archived reference.
