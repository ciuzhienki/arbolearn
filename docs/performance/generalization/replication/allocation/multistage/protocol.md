# A Second Move with Imperfect Information

Extend the [one-round game](../protocol.md). Retain the 80/20 bit and score both prior orientations for each seed. Use two panels of 256 consecutive seeds starting at 5177001 and 5287001. Test all allocations with three beliefs about the probability of the true majority bit. Use 0.8, 0.5, and 0.2. Hold the actual distribution fixed for scoring.

Both players move simultaneously twice. Only the reporter knows the persistent bit. After the first move, nature reveals a public cue equal to the bit with probability 0.9. The players remember their own earlier moves. They see neither the other move nor the score before the end. Each round pays one for a match to the guesser. The reporter earns zero for lying, one for a matched true report, and one half for an unmatched true report. Subtract 0.125 from a player's second payoff for changing that player's action. Average both rounds. Back up the first reward with weight one half and the second with discount one half.

## Budget

Use a new simultaneous search at each information set. At the opening, sample the bit from the guesser's belief or fix it to the reporter's bit. Simulate both moves and chance. Freeze each first policy as its empirical action frequencies. At the second move, condition the guesser's belief on the cue using Bayes' rule. Retain the reporter's known bit. Hold the player's first action fixed and draw the opponent's previous action from the corresponding frozen policy. Search every key including histories with zero probability. Reuse the same root seed for a given key across treatments.

All fits use 672 simulator transitions. Pay for 96 opening simulations of three transitions each and 384 closing simulations of one transition each. The first action budgets are 32 for the public guess and 64 across both private bits. At the second move reserve 128 for the four public histories and 256 for the eight private histories.

- **Equal** gives 32 visits to each of the 15 keys.
- **Split** changes only the two opening report budgets to 48 and 16 for the believed common and rare bits. An even belief keeps the equal split.
- **Reach** starts with Split. For each role at the second move, give eight visits to every key and distribute the remainder by the believed probability of reaching it. For public keys multiply the cue marginal by the corresponding first guess probability. For private keys multiply the prior by the cue likelihood and the conditional first report probability. Round down and assign leftover visits by descending fractional remainder, using lower indices first for ties.

## Evaluation

Integrate both bits, the cue, and every joint move exactly under the true law. Recompute both payoffs from the integer votes. Compare Reach with Equal and Split within each belief. Compare the correct and incorrect beliefs under each allocation. Report scores against truthful reporting as a control. Cross the final policies against both fixed opponents to separate each player's contribution. A change in the closing strategy can influence either player's payoff.

Average over the two orientations within seed. Report paired changes, standard errors and win, tie, and loss counts across seeds in each panel. Treat differences within 1e-12 as ties. Keep the two utilities separate. These are descriptive tests of budget allocation with imperfect priors.
