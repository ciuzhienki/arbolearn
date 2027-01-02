# Sharing a Fallback During Skill Validation

## Question

When two distinct skills compete, can they share a held-out trajectory from the fallback, improve the deployed return, and fit a hard budget for primitive environment steps? The prior [skill comparison](../option-selection/) fixed episode counts. Early exits made its primitive counts differ. A separate [reservation comparison](../option-reservations.md) reduced quotes for fixed programs. The present experiment keeps the full horizon bound on learned controllers. Only the number of rollouts changes.

## Frozen Design

Reuse the earlier selection study's recurrent teacher. Each fit draws 16 trajectories with 16 search visits per decision, zero root noise, a centered chance model, a converged critic, and true dynamics. O uses ordinary boundaries. K ignores closed-walk entrances. Both preserve command conflicts and failures. Use one free skill ID, the original projected observations, 64 physical steps per rollout, and discount 0.97. At each start, a fixed candidate uses its option whenever available and otherwise draws uniformly. U always draws uniformly. The teacher is privileged. The selector observes sampled rollout scores only.

Use five stochastic tasks from that study and three controls. The stochastic tasks are the two standard slippery lakes, the open corridor, the middle hazard, and the slippery cliff. Dry cliff, a hidden key, and the repeated reward task check empty proposals, hidden state, and long continuations. Keep all fits and ties. Block 499 is a separate smoke. Use fresh blocks **501 through 564** and **565 through 628** with no changes between panels. Multiply the block number by 100000 for the first training seed. Validation starts at offset 10000. The same block supplies all tasks, settings, and budgets. Each round uses a fresh seed pair at offsets 2i and 2i + 1. For two skills the first belongs to O on odd blocks and K on even blocks. Shared validation uses that first seed for both. All validation seeds are distinct from training seeds.

## Validation and Costs

Use caps of **1536** and **6144** primitive transitions per fit. Let H = 64. A single WorkRoot branch buys a complete balanced round, reserving the hard upper bound before execution and settling the actual number of primitive transitions. Each completed round counts once. A whole round must fit before starting it. O and K receive the same number of observations. One distinct nonempty controller uses a single pair and a 2H quote in every adaptive schedule. When both candidates are absent, the entire budget stays unspent. No arm gains credit for its unused remainder.

* D performs disjoint O versus U and K versus U comparisons with a 4H quote.
* C runs O, K, and U once each on the same seed and shares U. The quote is 3H. This changes the covariance and the number of observations affordable.
* L uses the same shared execution with the old 4H quote. C versus L isolates a change in admission on one recorded stream. Actual work still counts three trajectories.
* FD and FC take the first floor(cap / 4H) rounds of D and C when two proposals compete. With one candidate both take floor(cap / 2H). These fixed prefixes remove adaptive stopping and compare disjoint and shared observations at equal per-proposal sample counts.

The first decision uses only completed rounds. Longer runs and other arms cannot affect earlier choices. Replaying saved prefixes avoids collecting the same transitions more than once. Each arm is charged for all the transitions it would use in isolation. Confirm positive paired gains and the original fallback, O, K tie order with Skills::discover_validated. Charge teacher steps and model rows separately, since every arm uses the identical fit. Keep validation decision counts as a separate cost. Training, the two proposal fits, deterministic replays, and exact audit work do not count against the common validation cap. No wall-clock claim is made.

Freeze choices before evaluating the true expected discounted return J. Score each policy from reset with the original product model, retaining the continuation bit. Recompute those scores from command labels with the existing independent Python checker. Report the actual primitive steps paid, leftover capacity, number of rounds, and decision counts. Equal caps do not imply exactly equal realized spending. Report the subset where C paid no more than D descriptively. Exit times can depend on returns, so this subset and adaptive sample counts are subject to selection.

## Reading the Results

Primary contrast C minus D by stochastic task, panel, and cap. Report all gains, ties, losses, paired sample standard errors for the mean difference, worst blocks, and exact one-sided sign probabilities conditional on non-ties assuming exchangeable signs. Use tolerance 1e-10 times (1 + absolute J of comparator). A positive cross-family signal requires positive mean differences and probability at most 0.05 / 20 in both panels at the same cap on at least one lake and the cliff. Identify any reverse signals. These are familiar dynamics on held-out seeds. The study cannot establish performance on unseen environments.

Report the secondary telescoping contrasts FD minus D, FC minus FD, L minus FC, and C minus L. This identifies the cost of limiting validation, the shared randomness effect at equal sample count, and the extra observations admitted by refunds and the smaller quote. Distinct candidates, actual spending, and large failures are diagnostics. Keep failed cases and give no credit for ties. Effects across tasks or caps sharing a block are dependent. Never average absolute reward units across tasks.
