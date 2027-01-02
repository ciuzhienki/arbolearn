# Choosing a Report against a Fixed Opponent

[The earlier comparison](../drift/README.md#why-direct-decisions-won) found a large gap between an empirical mixed strategy and immediate reward maximization. On Sudden with 128 opening visits, changing the later actions to the most visited reports recovered about 0.102 point per stage. Changing them to Greedy recovered 0.280. Test two explanations on independent draws.

1. Can selecting the report with the highest observed mean improve play without new simulations?
2. Do simulations using the deployed decisions improve over random continuations, immediate scoring, and a fixed continuation rule?

An improvement against a weak rule alone cannot justify extra search. Require the second procedure to beat a simulation control selected on Sudden, an immediate policy using equal transitions, and both direct solutions before considering it useful here. The opponent never responds to reports. The study cannot justify replacing mixed strategies against responsive opponents.

## Information and Data

Use the [same four-round game](../drift/protocol.md#four-simultaneous-decisions). The reporter knows X, its previous reports, and all public cues so far. The guesser knows its own private opening draw G and the cues. It guesses the cue majority and reuses G on ties. Neither sees the other player's choices or any payoffs until game end. A report earns 0.75 for matching the guess and 0.25 for telling the truth. A switch costs 0.125. The return is the mean over four rounds with no discount.

Each stream logs eight batches of eight games with a truthful reporter. Before each batch, estimate the probability of G being one and the reliability of a cue using all completed games and one extra observation per outcome. Start both at one half. A completed opening payment of 1 indicates that G matched X. The other possible payment, 0.25, implies the opposite. The four simultaneous decisions share G. The three cues independently match X with the fitted probability in simulation. All candidates use the same past data and fitted model. Pay for all 64 logging games including the last eight, which never enter a fit.

Use Sudden for development and validation. The chance of X being one is 0.8 for four batches and 0.2 for the next four. Cue accuracy is 0.75. Add Noisy only in the blind panels. There the probabilities are 0.70, 0.70, 0.20, 0.20, 0.20, 0.85, 0.85, and 0.85. Cue accuracy falls to 0.65. These are previously studied conditions on new streams. Noisy changes the trajectory and noise jointly. A 75% probability of G being one applies to even seeds and 25% to odd seeds. No policy sees the true law or random seed. Pair the two schedules by the same random numbers. The true law enters only generation of the logged observations and offline evaluation.

## Same Samples, Different Choices

Use 64 visits to each of two opening keys and either 8 or 16 visits per later key. Include all 8, 32, and 128 later keys, even those unlikely to occur. Include every preceding cue and own report in a key. The uniform opening split avoids estimating a prior over X. No method uses an action prior. Freeze the policies for each batch before seeing any observations from that batch.

Reuse the portable simultaneous EXP3-IX [simulator](../drift/game.rs) and its reward range from −0.125 to 1. Each rollout draws a fresh G and continues to the end. Search expands its own tree with random playouts. Use one session per key with a common prefix across budgets. Record action visits and total remaining rewards in eighths. Recover the integer totals from the mean return per remaining round. Check rounding error below `1e-8`. Read the same samples six ways.

| Policy | Opening | Round Two | Round Three | Round Four |
|---|---|---|---|---|
| Mixed | Frequency | Frequency | Frequency | Frequency |
| Mode | Most visits | Most visits | Most visits | Most visits |
| Mean | Best mean | Best mean | Best mean | Best mean |
| Front | Best mean | Frequency | Frequency | Frequency |
| Later | Frequency | Best mean | Best mean | Best mean |
| Final | Frequency | Frequency | Frequency | Best mean |

Frequency samples from the action counts. Most visits breaks ties with report zero, unlike the earlier descriptive diagnostic. Best mean chooses among visited actions, comparing integer sums by cross multiplication. Break equal means with report zero. If just one action was tried, take it. In the last round the cues determine the guess and matching always wins by at least 0.375. A wrong choice by Mean at that point implies the correct action was never sampled. Report the probability of each cause under the induced distribution of visited histories. Do not count unreachable keys as actual mistakes. A high mean among few trials can be a selection artifact. We test the deployed rule, which cannot guarantee unbiased action values.

## Same Simulations, Different Continuations

Use a separate uniform simulation control. At each key, sample half as many worlds as visits. Try both first reports on each world. Draw G once and all remaining cues in advance. Share them across both first reports and all rules below. Also draw a sequence of independent fair reports for the remaining rounds. Use a common prefix of worlds at each key for the two budgets. Choose the report with the larger mean. Break ties with zero.

- **Random** plays the fair reports after the first decision. The two candidate actions use the same future reports. Deploy the best mean independently at every key.
- **Aligned** starts from the final keys. At every earlier key the simulation plays the already chosen later reports on their actual histories. Deploy that same table. Recompute each budget separately because the chosen later reports can change.
- **Cross** uses the Random opening and the Aligned table thereafter. The difference from Aligned isolates the opening with the later policy fixed. The difference from Random isolates the later decisions with the opening fixed.
- **Immediate** uses just the first reward of each paired trial. It tests sampling error against Greedy. A standalone deployment can stop after the first reward.
- **Fixed** uses the same worlds but plays the fitted Greedy policy throughout each simulated continuation. Deploy the sampled best means, including at later keys. This costs the same simulations and also uses 336 direct scores at later keys.
- **Wide** spends the transitions saved by Immediate on more paired first reports at each key. Multiply the number of trials by the remaining path length in transitions, respectively 7, 5, 3, or 1. Retain the original paired draws and use a separate stream for the extra guesses.

The fair next report under Random makes the expected next switching cost 0.0625 after either current action. All later decisions in a paired world are identical. Random thus adds zero-mean switching noise to Immediate whenever a round remains. Comparing Aligned with both controls guards against attributing simple noise removal to better matching of later actions. Fixed asks if using the sampled deployment table adds value over a continuation based on a direct solution. It gives the simulator more arithmetic and structural knowledge. No comparison changes the observation history.

Each full simulation uses one transition per simultaneous move and one per cue. All full policies pay for 1,472 or 2,816 simulations per batch on the two budgets, taking 3,008 or 5,120 transitions. Random, Aligned, Cross, and Fixed reuse worlds, so they need 736 or 1,408 draws of G and 384 or 576 cue draws per batch. EXP3-IX needs twice as many independent world draws. Immediate requires 1,472 or 2,816 transitions, and Wide requires 3,008 or 5,120. They use one private guess per two transitions and need no cues. Random, Aligned, and Fixed hold the first action allocation, paired worlds, and transition counts fixed when changing continuations. Comparing Mean with Aligned changes several factors.

## Strong Controls and Selection

Greedy maximizes expected immediate reward under the fitted model. Plan maximizes expected total remaining reward under the same model. Both exploit the known payoff formula and the guesser's fixed rule, with ties going to report zero. They evaluate two immediate action scores per key. Plan adds 168 continuation lookups. Count 340 scores per batch alongside the simulation costs. Direct knowledge of the problem structure can outperform estimates from samples.

For each budget select one of Mean, Mode, Random, Immediate, Wide, Fixed, Mixed, Front, Later, and Final on Sudden validation. Use the highest mean observed score, preferring the first listed policy within `1e-12`. Each has the same validation opportunities. Immediate needs fewer transitions. Score by averaging over the eight realized games in each batch and integrating played action probabilities on those histories. The opponent and cue process are independent of reports, so all candidates can use the same completed observations. Freeze the winner as Selected. Report the entire grid, including development results. The development grid never sets the control.

For blind scoring integrate under the actual law over X, G, every cue sequence, and every report sequence. Separately compute final disagreement and classify it by whether the better action was tried. Check the scores with an independent implementation. Scoring work is offline and separate from model fitting and simulation. No blind scores enter a live policy. Report actual shared collection and separate deployment costs, including validation and diagnostics.

## Tests

Within each complete stream average the eight paired batch differences. Compare the following 20 pairs under both schedules and both budgets. Each row subtracts each reference from the first policy.

| Policy | References | Question |
|---|---|---|
| Mean | Mixed, Mode, Greedy | Does the best mean improve over mixing and other choices? |
| Mode | Mixed | Does picking the most visited action help? |
| Final | Mixed | Does changing just the final round help? |
| Later | Mixed | Does changing all later rounds help? |
| Front | Mixed | Does changing just the opening help? |
| Aligned | Random, Cross, Immediate, Greedy, Plan, Selected, Fixed, Wide | Does using the deployed continuation help and beat strong controls? |
| Cross | Random | Does changing the later table help? |
| Immediate | Greedy, Random | What do sampling and random continuations cost? |
| Wide | Greedy, Immediate | Does more sampling improve immediate decisions? |

Each of the two panels supplies 384 streams, balanced by guess bias. Pool them into two groups of 384 by bias. Use the mean of the two group averages. The variance estimate is the sum of the two sample variances divided by 1536. Give each of 80 two-sided normal intervals error `0.025 / 80`. A gain requires positive standard error, a lower limit above zero, and positive means in both panels. Reverse these conditions for a loss. Normal intervals assume enough independent streams per group and can miss rare tails. Report wins, ties within `1e-12`, losses, worst stream, worst batch, and both group and panel means.

Count a severe stream if the first policy loses more than 1/32 point per stage in any expected batch score with tolerance `1e-12`. Test each bias separately. Use exact one-sided binomial upper bounds with error `0.025 / 160` each. Require both bounds below 5% for a safety check. Mean and risk comparisons together use 5% nominal error. Keep a repeated comparison if Selected coincides with another control. It supplies no independent evidence. Batch averages cannot bound realized losses on individual games.

Require a gain and safety in all four conditions for each claim separately. The first tests Mean against Mixed. The second tests Aligned against Random, Immediate, and Fixed. Report success against each separately and require all three for the joint claim. The stronger practical test requires the second and the same gains and safety against Greedy, Plan, Wide, and Selected. Plan is optimal for its fitted model. A win on the true law would require an advantage under model error. All other comparisons diagnose the source of a difference. A failed test does not establish harm. No result changes a default.

## Cold Starts and Sensitivity

Keep the first batch in every main test. Also report the difference over the remaining seven batches, counts of severe streams per batch and after the first, and the interaction Mean minus Front minus Later plus Mixed. These summaries are descriptive. A deficit of 0.03 in every batch would evade the severe threshold. A loss of 0.04 in one batch would cross it even with gains of 0.01 in each other batch.

At the first opening with X equal to one, Immediate sees 32 fair draws. It reports zero if at most ten are ones, with probability 0.025051. If only this opening changed while all later reports followed Greedy, the first Sudden batch would lose 0.1375 per stage at a guess bias of 75%. That event alone would average 9.62 occurrences in 384 streams. At most five severe streams can meet the corrected 5% limit, so this illustrative event rate has only an 8.03% chance of passing. The actual policies also change other actions. This calculation illustrates the difficulty of clearing the safety gate and does not predict a policy's full risk. Keep the gate unchanged.

## Freeze and Stop

Use synthetic keys for debugging. Development begins at 19,410,000 for 32 streams. Validation starts at 19,420,000 for 128. The values below are SHA-256 digests of separate local 32-byte random draws. Convert the first six bytes of each original draw to a big-endian integer and multiply by 65536. Each panel uses 384 consecutive seeds. Require starts at least 67,108,864 and disjoint ranges from each other and both earlier drift panels. Abort and recommit on collision.

- A uses `3b77a147e0420a7e454d420e552369a5eb680f6166f0ebd2943ac5c93712f7a4`.
- B uses `c7364bd024ede78ee588bca4a2f925cf7967ea1eb657c94ce88e2a7fed25ad5b`.

Freeze the source inventory before validation and the chosen controls before the blind panels. Keep the draws in a private laboratory copy until both panels complete. Include the revealed draws with the reproduction instructions. There is no external custodian. Monitor only status and elapsed time. Preserve interrupted runs and allow only unchanged restarts in fresh directories. Document any restart. Do not drop or extend samples. Treat any later analyses as exploratory.

## Revisions before Collection

The first reviewed draft had SHA-256 `49eeca29682d631a216b7b2dd65b76175cba8813331e7444e773c7f2a5b648a8`. We aligned tie handling, added the Fixed and Wide controls, expanded validation and error correction, tightened the claim about continuations, checked first-batch sensitivity, and clarified how the seed commitments work. The two original draws remain unchanged.
