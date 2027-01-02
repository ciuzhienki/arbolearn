# Audit the Entire Command Before Choosing

Keep the [slippery cliff setup](../protocol.md), both menus, and the training history used to freeze the skill. Pair all methods on the same state-specific UCT stream and the same 96 or 768 primitive calls per state. Keep the 37 local decisions independent. Audit draws have separate streams per command. Charge the primitive transitions of the final incomplete simulation without using its vote. Each completed simulation records both the first primitive and the entire first command. The skill always releases within 11 steps, below the search depth of 24.

Use seeds 3877001--3877016 for development only. At high budget, stopping after 14 clean probes gave poorer shared-model estimates than uniform sampling. Raise the clean count to 70 at 768 calls. Freeze the code and protocol before the historical replay and fresh panels. Use 128 consecutive seeds starting at each of 3277001 and 3387001 for the previous 1,024 comparisons. Validate Full and Any against every archived decision. Repeat on new panels starting at 4077001 and 4187001 with 128 seeds each. Retain all starts, menus, seeds, and caps.

## Local Policies

**Full** uses the original UCT vote. **Any** excludes a command if any visit starts with a fall. **Whole** extends that veto to all primitives of the first command. Both vetoes fall back to Full if every vote is excluded. **Posterior** applies the following risk readout directly to the full search.

Assume prior probability one half of zero failure risk and one half of a uniform failure probability. With `n` trials and no falls the predictive failure probability is `1/(n+2)^2`. After `k > 0` failures use `(k+1)/(n+2)`. This prior is a modeling choice. Check estimates against actual risks, including the commands with no observed failures. A finite clean sample cannot establish safety.

Combine probes and completed root visits for each command. Keep visited commands within 0.01 of the minimum predictive risk on the whole menu. Prefer more visits, then a higher search mean, then earlier vote order. If no visited command qualifies, choose the minimum-risk command in legal order. Each of the following methods gives all remaining calls to UCT.

- **Uniform** probes in legal order until spending half the call cap. It counts falls anywhere in a command.
- **Adaptive** first probes untested commands, then probes the clean command with highest predictive risk. Resolve ties by legal order. Retire commands after a fall or when their risk is at most the risk of `floor(cap/12)+6` clean samples. Stop when all commands retire or the soft half-budget is reached. A final probe can cross that boundary to finish a skill. It cannot overrun the hard cap.
- **First** uses the adaptive procedure with first-step failure labels, including for allocation. Pay for full execution in both cases.

## Separate Shared-Model Diagnostic

Pool the same audit histograms over all 37 states, without further simulator calls. This changes the information available at a decision and adds CPU work. Estimate the distribution of command duration, next state, and failure. Compute a finite-horizon empirical backup at each primitive time remaining from 1 to 64. A command costs one per primitive until completion or the horizon. A fall adds 99 at release. Weight the extra charge by the posterior predictive risk, using the observed failure lengths or the sampled duration distribution if there were no failures. Retain the empirical successor distribution. Freeze the greedy 64-step policy and use it at every decision.

Compare **Pooled** on Adaptive data against **Empirical** with raw failure frequency on those same samples, and **Pooled Uniform** using histograms from Uniform. Keep these results separate from local UCT results.

## Outcomes

The primary comparison is Adaptive against Full on mean undiscounted return over all live starts at 64 primitive steps. Count losses with tolerance 1e-10. Report how many of the earlier losses under Any persist, how many new losses appear, and the direct comparison with Any. Report paired mean and standard error by menu and cap. In combined comparisons first average within a seed for standard errors. Keep historical and new panels separate.

Integrate the exact dynamics only for scoring, after choices are frozen. Report completion, probability of at least one fall, expected fall count, and completion without a fall. Include the reset start separately. Compare against Uniform for the allocation effect and First for the duration effect. Check forward probability propagation against backward evaluation. The study covers one family of dynamics and does not certify safety.
