# Does Adaptive Trust Survive Equal Tuning?

The [earlier study](../trust/README.md) tuned the exploration bonus for Target and gave most policies its choice. Practice had its own search. Test whether Evidence can improve on a constant source weight when each policy tunes both exploration and guard memory for itself. A win would concern the complete tuned policy on new histories of this game. The game and its reward changes are already known. This experiment cannot establish transfer to a new task.

## Policies and Budgets

Reuse the [histories, laws, and observations](../trust/protocol.md#paired-histories) and the [delivery estimates](../trust/protocol.md#decisions). Start fresh at each condition. Use the same 24 source attempts, local permutations, transition probes, practice routes and slips, and eight live tapes per history and horizon across policies and all conditions. Each player sees only its permitted data. The high and low quality instructors alternate by history, starting with high. The two horizons use separate tapes.

- Target learns solely from target play after probing the graph. Quarter gives the source estimate 25% weight, the value selected in the earlier study. Evidence revises the source weight separately at each destination. Practice uses Target after 56 additional unguarded attempts.
- As a sensitivity check with a larger tuning budget, Selected chooses among fixed weights 0, 0.25, 0.5, 0.75, and 1 on validation. Its first two candidates are Target and Quarter. Reuse their runs. Add three separately tuned policies. Selected uses 45 development configurations and five validation scores per horizon. The other four policies each use nine and one. Selected may fail to improve on Quarter.
- All policies score eight routes per stage and take three primitive steps. Report score counts and environment calls. Arithmetic differs, especially for Evidence. We make no timing claim. The [setup costs](../trust/protocol.md#two-costs) remain separate. Target uses 98 steps and Practice uses 266. Positive source weights and Evidence cost 98 with a complete fit, 196 with demonstrations alone, or 268 from scratch. A shared fit costs 98 plus 170 divided by the number of targets.

## Selection

For each policy and each horizon of 12 or 48 stages, evaluate the same nine configurations on development. Cross bonuses of 0, 0.25, and 1 with windows of one, four, and all available guard observations. Index by three times the window index plus the bonus index, starting at zero. Maximize total return over the six equally weighted development conditions. These cross rewards AB, AD, and BE with both guard schedules at 5% slips. Break ties by smaller bonus then shorter window.

Freeze the seven pairs of settings. Run each winner exactly once per validation history under the same six conditions. Only Selected uses validation for a choice. Pick the fixed weight with the largest total return per horizon, breaking ties by smaller weight. Freeze both winners before opening either blind seed. Compare the four named policies and Selected once per distinct policy on each blind history. Cross rewards AB and AE with steady and changing guards at 9% slips. Report the three extra fixed weights separately in the cost ledger. All setup samples are shared within history, including across configurations.

## Seeds and Replication

Develop on seeds 8710000 through 8710031. Validate on 8720000 through 8720095. Two independent local draws of 32 bytes give starting seeds for the blind panels. Read the first six bytes as a big-endian integer, multiply by 65536, and use 384 consecutive seeds. Check all four splits against each other and both earlier studies. Stop and make a new commitment before proceeding if a collision occurs. Each panel contains 192 histories of each instructor quality. Only the new seeds are hidden. No external custodian holds these SHA-256 commitments.

- A uses `3eb116c41bb00d1e6be0e63efd429e7706e4bacd20624f7e75779e517cb6d534`.
- B uses `a87826e9ec03e66189ee5b5848f5fa61cd8d63406065830ebf3d1185dcacee5a`.

Freeze the protocol, source fingerprints, and analysis before collecting development histories. Use all 768 blind histories. Allow no early stopping, exclusions, or additions. Observe only elapsed time and exit status until both panels finish. An interrupted panel may restart unchanged. Treat changes after opening the panels as exploratory. Independently replay source training, evidence updates, every decision, payoffs, costs, and selection. Record stream digests. Use the previous Rust history and game code verbatim with a new menu in a temporary build directory. One CPU suffices.

## Tests and Decisions

The primary comparison is Evidence minus Quarter in all eight horizon and condition cells. Secondary comparisons use Target, Selected, and Practice. Both settings require all eight Quarter checks first. Reuse also requires all 16 checks against Target and Selected. Starting from scratch also requires all eight checks against Practice. Keep both labels if Selected duplicates another control. Require both conditions, so the stricter margin binds. Each check requires both the mean and severe loss criteria. A secondary result cannot rescue a failed primary comparison. Keep all methods experimental.

- Require superiority over Quarter and Selected after the move and preservation on unchanged rewards. For Target require superiority on unchanged rewards and preservation after the move. For Practice require preservation everywhere. Superiority uses margin zero. Preservation tolerates a cumulative loss of half a point per tape, a margin of `−0.5 / horizon` per stage.
- Pair tapes, average return differences per stage within each history, and pool the 768 histories. Give the two instructor qualities equal weight and estimate the standard error from the two sample variances divided by 384, summed, and square rooted, then halved. Require the lower confidence limit and both panel means to exceed the margin. Zero standard error passes only preservation when every paired tape ties.
- A severe history loses more than 12 cumulative points averaged over eight tapes. Require the one-sided exact binomial upper bound for each instructor quality to be below 5%. Check both sample sizes before computing the bounds. At most six severe histories per group of 384 can pass. The threshold corresponds to a loss above 1 per stage at 12 stages and above 0.25 at 48. The bound applies only to averages over tapes. Report wins, ties, losses, medians, worst losses, and severe tapes descriptively.
- Split a single 5% family error budget equally between average performance and severe risk. Use two-sided normal intervals at error `0.025 / 32` per mean and one-sided Clopper-Pearson bounds at error `0.025 / 64` per rate. Bonferroni allows overlap across conditions and repeated controls. The mean intervals assume independent histories within strata and adequate normal approximation. Coverage can deteriorate if differences are sparse. Report nonzero counts, zero variances, and choices at grid boundaries.

## Protocol Review

The initial protocol digest was `0600b2474ca21ef74bdc10663e05522d3cfcdb631635869efdcb79f4f37beed3`. Review clarified the common primary requirement, extra selection budget, dependence across conditions, handling of missing runs, and sensitivity checks. Both seed commitments stayed unchanged.

The first implementation manifest had digest `1129030327bd90054662d39edad162bd97ea4149799691b7a17ecec086ab2c08`. Before collection we added explicit decisions for both settings, panel identity checks, staged commands, and synthetic tests. The estimates, margins, and draws remained fixed. Only the paying destinations determine which practice routes produce positive feedback.
