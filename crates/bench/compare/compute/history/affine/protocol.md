# Development Protocol for Noisy Policy Targets

## Scope and Status

This is a mathematical development exercise under the [research stages](../../../../../../docs/alpha/research.md). It uses two previously discussed failure mechanisms, conversion of one sample per action into a policy and restricted output precision. Earlier deterministic checks on the lake and inventory found that softening the expert labels could recover the same mean ranking. This is why the new question concerns the **largest achievable margin** over every inverse temperature.

We designed the distribution, effect size, and precision together to test a mechanism. Choices here already reflect development calculations. These are neither unseen tasks nor precommitted estimates of how often a deployment benefits. No recorded training data, holdout outcomes, seeds, or remote jobs enter the tests. No stochastic fit or benchmark is scheduled.

## Reference and Controls

Use the [three-action law](proof.md#one-observation) with δ = 1/32, unknown sign, and a common sign for all n complete observations. Evaluate equal weights on the positive and negative laws. Use n in 1, 8, 32, 128, 512 and 1,024. Treat both risky actions identically in the two-code learner. Each code has logits (0, 0, ±3/8). The sign determines a greedy decision. Charge a mistake δ and report accuracy and expected regret. All controls see identical information about the two risky actions being exchangeable. The method that estimates them separately deliberately ignores this information.

Compare the exact cross entropy minimizer after converting each noisy row to an affine label with bound two or to a conventional softmax label. Use all of the following controls.

- Count the individual risky means and choose the first largest empirical mean, with safe last. This exposes the cost of estimating equivalent actions separately.
- Pool the two risk observations into one mean. Compare with zero or use a symmetric squared error readout. Also use binary softmax over the pooled class and safe action. Both risk actions still consume an observation.
- Give conventional three-class softmax the largest balanced accuracy at each n among 15 choices of z = tanh(β/2). Use zero, powers of two from 2⁻¹² through 2⁻¹, 0.75, and the limiting greedy rule at one. This supplies privileged knowledge of the law for selecting a setting. Also bound every possible common β analytically, even if it depends on the sample. One β applies to all n rows.
- Subtract the uniform distribution from the softmax target, amplify by 1/(2β), then restore uniform mass. Use β = 2⁻²⁰ for the proof. A preliminary calculation at 1/1,024 produced the same six accuracies. The smaller choice allows a uniform rounding bound. Use a stable evaluation of the difference before rounding. This is a strong control for the small signal at low inverse temperature.

Check each sign, common delayed discount, an additive shift, an outcome-dependent scale, shared noise, and the precision of a completed label. Distinguish rounding each target from rounding a mean probability once. Check finer codes ±1/1,024. The preliminary class with safe logits −1/64, zero and 1/64 allowed the legal order of tied actions to decide the result. Keep that example as a sensitivity check. The symmetric pair removes ties between the safe action and the risky group. We also considered two asymmetric codes before choosing the symmetric pair.

## Cost and Verification

A simulated application would pay for 3n action outcomes, including the constant safe reward. Charge every step of a delayed outcome. The analytic calculations enumerate counts or use probability sums, so they consume zero simulator or model calls. No learner update, tuning run on training data, or wall time comparison is implicit. The chosen family is synthetic. Past development costs of the incumbent learners are unknown.

A pooled sign decision needs one counter per problem. A target conversion scans the K returns to form a mean and emits K probabilities. The output shape and number of forward calls can stay fixed. Amplified softmax also evaluates exponential functions. A trained learner could have extra host, replay, and device costs. Those costs remain unmeasured. The three-class control has 15 grid scores per n and an analytic upper bound. The affine label and the direct sign controls have no settings to tune on this law.

Require agreement between integer counts and conditional binomial sums. Check ordered outcomes directly at four menus. Reject a calculation if probability support, code losses, or the independent action probabilities disagree beyond the test tolerances. The exact probability bounds use integer and rational arithmetic. Unit tests use double precision for the second implementation.

## Stop and Reopen

**Stop before training** when the best feasible direct method attains the information bound, or when the proposed advantage already vanishes under a cheaper transformation with the same label access. No increase in the number of seeds can create opportunity on the current law.

Reopen development only with a real workload that cannot rely on fixed known groups or a tiny state table, has complete bounded action labels available at comparable cost, and has a measured restriction on possible predictions. First inspect the actual legal logits and attainable margins. Require a repeatable failure on the observed scale of logits. A fine code spacing, unknown target range, missing actions, or an already aggregated teacher can remove the reason to train. An empirical decision error by an unconstrained network alone does not establish this mechanism.

For a qualifying new workload, freeze a new protocol before opening observations. Retain direct empirical means, the best justified pooling or exact plan, value regression, a fixed average and its last model, ordinary softmax with a tuned temperature, and the amplified control. Match the action observations, training and validation labels, student architecture, parameter budget, and optimizer trials. Give each fitted objective up to six choices on the same development labels, including candidate rates and averaging choices. Never charge a free control for artificial fits. Allow one separate development correction of at most six choices per method only for a demonstrated defect such as intermediate rounding that destroys an otherwise resolvable signal. Keep the original comparison. Recheck with a fresh source lock before retesting.

Before allocating a validation or blind panel, name the new task family, how it was selected, feasible gains against the strongest baselines, measured costs, severity limit, and multiple-comparison procedure. Include both sign directions and report the worst regressions as well as mean return. A new seed alone cannot count as generalization.
