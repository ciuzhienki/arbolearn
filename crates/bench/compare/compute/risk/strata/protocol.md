# Can Stratifying Each Noise Coordinate Improve a Skill Choice?

This is a finite mathematical comparison. Integrate every sampling law exactly, then evaluate the selected skill on independent deployment noise. The outer cases are deliberately specified stress tests. Their mean describes the stated mixture only. There are no sampled panels, confidence intervals, seed claims, or proposals to change a default.

## Information and Return

A controller chooses one of two skills. Both take T ticks. Guard costs an extra c return units. A fall costs 100 units and ends in failure. Success is the only other outcome. The release score is minus elapsed ticks minus both applicable costs. The graph allows no reset, retry, interruption, early termination, or second fall. A skill executes all T ticks even if it has already crossed a boundary.

The controller knows the profile name, T, c, and total budget. It cannot read the hidden setting, hazard intervals, probabilities, simulation state, future releases, or deployment noise. An eligible simulator accepts a fresh external uniform variate at each tick and returns the outcome at release. The controller buys complete simulated skills, then maximizes sample mean return. An exact tie goes to Dash, the skill without the extra charge. Evaluation uses a fresh independent deployment of the chosen skill. It covers the complete mission and includes the T deployment ticks.

The following continuous generators describe the offline integration. Scale a unit uniform by Q = 2,400. Call the resulting coordinate u. At a tick with hazard window [l, r), the signed margin is the smaller of u − l and r − u. The state starts at −1 and takes the maximum of itself and that margin. A fall means a positive state at release. Endpoint coincidences have probability zero. Each coordinate has a fresh draw. A window of width zero is empty. Except in Cross the response can rise and fall as the coordinate increases.

* Rare and Gate have a single exposure on the last tick. Both windows start at 600. Their Guard widths are zero and 480 respectively. Dash width is q.
* Late exposes the last two ticks. Each Guard width is 48 and each Dash width is q. Windows start at 600. Mirror reflects just the Dash windows about 1,200, preserving its marginal law. It changes the coupling when both skills receive the same coordinate.
* Trail exposes all 16 ticks. At zero-based time t multiply widths 4 and q by 1 plus the smaller of t and 15 − t. Start at 120 × (1 + t) and reflect Dash on odd ticks. This supplies moving exposure, variation over time, and overlapping risks.
* Cross replaces the maximum by multiplication by (u − w)/Q at both ticks. Guard uses w = 0 and Dash uses w = q. This flips the sign on each hit. At q = 1,200 the last sign depends entirely on the interaction between coordinates. Retain this case even if the variance increases.

| Profile | T | Extra Cost | Development Settings | Validation Settings | Evaluation Settings |
| --- | ---: | ---: | --- | --- | --- |
| Rare | 2 | 2 | 10, 96 | 18, 82 | 6, 24, 72, 108 |
| Gate | 2 | 13 | 528, 1200 | 576, 1128 | 480, 600, 960, 1248 |
| Late | 6 | 8 | 72, 250 | 104, 216 | 60, 128, 174, 312 |
| Mirror | 6 | 8 | 72, 250 | 104, 216 | 60, 128, 174, 312 |
| Trail | 16 | 10 | 5, 14 | 6, 12 | 3, 7, 10, 18 |
| Cross | 2 | 20 | 120, 840 | 240, 960 | 60, 180, 540, 1200 |

## Sampling and Fixed Controls

Buy 8 or 16 complete simulations before deployment. Start with equal counts for Guard and Dash. The independent designs can divide a fixed budget unevenly. Compare all of the following.

* IID uses independent uniform coordinates on every path.
* Latin independently permutes the n strata of equal width for the n paths of one skill at each time. Add independent uniform jitter inside each stratum. Repeat independently for the other skill. Commit all counts before sampling. No stopping rule or outcome can change these permutations.
* Common gives the first paired paths identical independent coordinates across skills. If one skill has extra paths, those get independent new coordinates.
* Joint shares the full Latin design across skills. Use this interaction check only at equal counts. A partial permutation would change the design.
* Fixed chooses one skill for the entire profile and never calls the simulator.

For each profile and budget separately rank Guard fractions 1/2, 1/4, and 3/4 for IID, Latin, and Common by exact mean return on the two development settings. Validate only the first two, selecting the higher validation mean. Resolve both ties by the listed order. Fixed validates both choices and resolves ties toward Dash. Keep all candidates in the report. The selected choices are constant across evaluation settings. This is privileged tuning on specified training distributions, available equally to the three adjustable designs. Use the extra evaluation settings only after selecting. Give each setting in a profile equal weight and each profile equal weight.

## Checks and Predictions

The primary question is whether Latin lowers ordinary mean action regret compared with IID at both budgets. Test this first at equal counts and then under independent tuning. Also require lower tuned mean regret than Common and Fixed, no profile with greater tuned regret or fall probability than tuned IID, and no profile with higher probability of a severe mistake than tuned IID. A severe mistake chooses a skill whose expected return trails the better one by more than ten units. A tie or loss on a required strict comparison fails the screen. Joint is a diagnostic. Show where the answer changes with a common tape and whether the variance of the estimated return difference and the probability of a ranking error move together. Include an explicit counterexample if either implication fails.

Report the probability of each choice, expected deployment return, regret, probability of selecting a worse skill, severe mistake probability, and deployment fall probability. Track uncertainty about the choice separately from randomness during deployment. Verify normalization and the two marginal means exactly for every design. Check small designs independently by enumerating labelled permutations and using the simulator directly. Include a case where a later hit changes the outcome after an earlier one.

Charge T simulator calls for every complete simulation of either skill including those sharing random inputs. Separate the counts of external scalar draws, random permutations, and bounded integer draws for Fisher-Yates. Count the single T-tick deployment separately. The exact calculation uses integer masses and partitions at interval endpoints. It buys no random simulation calls and requires no files of observations. Simulator budgets specify the policy being integrated. Wall time to evaluate the integrals has no deployment interpretation.
