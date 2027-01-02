# Recorded Policy Menu Plan

The following text records the study design before the first run.

```text
Study switch points at real decision boundaries. Freeze before evaluating candidate actions.
* Sample three established budget tasks Lake, Cliff, Contracts on two disjoint panels 7305100..7305116 and 7315100..7315116. Use Planning Spec::adaptive(defaults, Noise::Zero), trust 1. No calibration. Freeze the distributions proportional to positive visits of 8/128-budget roots separately at all decisions in the fitted model. A single legal action (or solved recommendation with zero visits) is a point mass. Keep duplicate policies and all legal masks. No changes based on true labels or verifier.
* Compare exact expectations from the true task start for the two fixed policies, Bellman-selection among policies (Mdp::policy_menu), unconstrained choice from all positive slots (mixture_union) and baseline-tail transfers (guarded_countdown). Use GAMMA=0.9, horizons 8 / 128. Each picker trained on the fitted model, independent same-size verifier and oracle task separately. Score the complete frozen horizon-dependent policies directly in the true task under their actual probabilities, including ties. Never feed true values back into any earlier choice. Count gains, harms and unresolved differences at 1e-9, publish signed changes and extreme cases by task and panel, no task averaging. Check exact dominance on every state at every remaining depth in the oracle and on each planning model prior to deployment. Explicitly test that recombining chosen rows on the original task matches the compiled chance model. Retain all failures.
* This is a quality and semantic check on the same search outputs. Different admissible policies and planning workloads, no timing claims. Validate cross-environment through regular tests using distinct seeds. Archive exact protocol for a second run.
```
