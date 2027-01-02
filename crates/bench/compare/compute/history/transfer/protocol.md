# Can Source Returns Choose a Policy for Direct Transfer?

In the [first study](../README.md) uniform averaging improved interpolation but lost to a single checkpoint when transferring from Reserve to Service. Test whether a learner can avoid these losses by comparing completed policies on independently sampled source transitions. Keep training, target copies, and inference unchanged. No target transition, reward, or label may influence the policies, controls, or selection.

## Tasks

Train only Dispatch and Reserve under the [existing laws](../protocol.md). Keep the state, action, feature order, and discount unchanged. Evaluate each policy directly on two tasks, without further updates, relabeling, or calibration.

- **Service** uses the previous target law. Its earlier failures motivated the experiment. It is a known task withheld from fitting and selection.
- **Maintenance** is a new target with geometric reductions in failure probability. For context `x`, stage `t`, condition `s`, and action `a`, success probability is `p = 1 − (0.25 + 0.35x + 0.20(1−s)) × 0.6^a`. Success `y` sets the next condition. Reward is `0.36s + 0.75y − 0.19a − 0.7(1−y)[t=2]`. The terminal failure penalty and action response differ from Service. The designer knows both laws.

Primary returns average the 30 source training states under the new law, separating task transfer from state interpolation. Separately report source and target returns on the 24 held-out interpolation states. Only the evaluator can read interpolation predictions. Use exact discounted returns by backward induction, discount 0.95. Validate target returns independently by forward propagation of probability mass.

## Freeze and Selection

Use the earlier 32-unit Huber Double DQN, Adam, and 28-update target copies. Read nine checkpoints at `T/3 + jT/12` for `j = 0..8` after copying. Budgets of 336 and 672 updates share a training history. Each update samples one new transition per source state and action for 90 in total. Break equal predicted single-precision scores by lower action index.

Before development, freeze this protocol and code with SHA-256 and commit to four local 128-bit random roots. For each source use 128 development fits, 128 independent validation fits, and two blind panels of 1,024 fits each. Derive replay, initialization, and calibration seeds from separate domains in [the decoder](panel.py). Check uniqueness against each other and both earlier studies. Keep blind roots private until both panels finish. Inspect only status, timings, and checksums during collection. This is an internal test without an independent custodian.

Each budget gets seven independent calibration batches with separate seeds, shared between all policies for that fit. None enter the shared learner or the three candidate models. In each batch, follow each policy on the sampled transitions from all 30 starts. Reuse the same sampled outcome for a state and action. Compute the value by backward induction, then average over starts and batches. Each sample path visits each stage at most once. Reusing successors correlates starts. The independent unit for analysis is a fit.

Select by the highest mean sampled source return across development fits within each source and budget. For ties within 1e-10 use the first eligible choice.

- **Single** searches all nine checkpoints in reverse order.
- **Fixed** searches two exponential averages with new weights 0.25 and 0.5, then uniform averages of the last two, three, five, and seven checkpoints in order.
- **Uniform** always averages all nine parameter vectors.
- **Select** chooses among uniform, fixed, and single in that tie order on the current fit's calibration batches. Development fixes the two controls before validation. No per-fit parameter tuning follows.

**Extended** is a separate descriptive control. In validation and on blind seeds fork Adam and the target after update `T`. Use the seven calibration batches for seven further updates on the fork. Average nine snapshots at `floor((T+7)(4+j)/12)` for `j = 0..8`. Before the fork, accumulate the first eight from the shared learner. This matches sample counts with select. It requires 210 additional online rows and seven backward passes. Its snapshots no longer coincide with target copies. Never include it in ranking, development, or the three-candidate upper bound.

Validation reports independent source returns for the original policies, including selection optimism, without retuning or stopping. The Rust worker records the sampled scores and choices before any target evaluation. The reviewer reconstructs all source batches and scores independently, then repeats each choice. For the first fit of each source and panel, retain all nine vectors per budget and check predictions against direct weighted sums.

## Inference

Pool 2,048 paired differences per cell. The 36 primary contrasts comprise four comparisons on each target, source, and budget, plus select against uniform on each source and budget under the original source law. For each target compare uniform to single and select to single, fixed, and uniform. Evaluate the latter three together before recommending selection. Also report uniform against fixed descriptively.

Reuse the [paired statistics](../shrink/stats.py). Allocate 0.025 family error to two-sided normal mean intervals over 36 contrasts and 0.025 to one-sided exact binomial upper bounds over 72 severe loss directions. As a robustness check use 262,144 percentile bootstrap draws of paired fits stratified by panel with a common sequence of indices from Python's `Random(9254)`. Round paired differences to multiples of `2^-42` before packing. The bootstrap leaves 91 draws below its lower endpoint. The mean intervals are approximate. The same fits serve both budgets and targets. No inference covers other target laws.

Count changes within 1e-10 as ties. Retain the conventional useful effect of 0.0005 and severe decline of 0.025. A useful gain requires both adjusted lower endpoints above 0.0005, both panel means positive, and a forward severe upper bound under 1%. Test losses symmetrically. Practical parity requires both intervals inside ±0.0005 and both severe bounds below 1%. Report directional gains that fail the risk test. Require useful gains over all three alternatives on every target cell to recommend selection for direct transfer. Require uniform to beat single under the same gates everywhere to recommend that substitution. For paired standard deviation 0.03, a normal test alone needs about 0.0033 mean gain for 80% marginal power. The risk gate permits only six severe losses in 2,048 pairs. Under independent normal differences with that mean and standard deviation, severe declines have probability 17.3%. Joint power is then at most the probability of passing the risk gate, below `2e-156`. The gate tests stringent safety. We make no normality assumption for the actual risk bounds.

Separately count how often select removes or adds severe losses relative to single compared with uniform. Give two-sided exact paired sign tests on discordant events with Bonferroni adjustment over the eight target cells as a secondary family. Require a corrected probability below 0.05 with more removals than additions to establish a reduction against uniform. Break removals down by choosing the fixed average or falling back to the single checkpoint. The latter guarantees zero loss against itself. Report mean return alongside that result.

Report selection frequencies, source and target order agreement, diagnostic choices by exact source or target return, and adjacent exchanges of the selected index within panel. Exclude pairs tied on either side from order agreement and report eligible counts. Swapped errors use the exchanged pair as the unit. For each exchanged pair subtract the actual number of severe losses against single from the number after swapping. Test the sum by an exact two-sided sign flip per pair. The null treats both assignments as equally likely given the policies and the unordered indices. Use a separate Bonferroni correction across eight cells. Attribute a reduction to fit-specific selection only if both tests pass at 0.05 in the favorable direction. These secondary families have no joint guarantee with the primary family. Exact source ranking isolates sampling error for this selector. Exact target choice bounds only the three available policies. Neither diagnostic is deployable. Include worst losses and comparison counts. Report calibration costs separately from training, offline evaluation, and single-model inference. Charge all policies the same calibration in the paired comparison and identify the work each fixed rule could omit.

## Protocol Revisions

Independent review identified the automatic protection from choosing single. We added the exchange test, separated the costs, and included the extended learner to account for the samples that fixed methods can save. We increased bootstrap draws fourfold for greater precision at the tails, kept the original primary comparisons, and checked the source decisions by independent path replay before collection.
