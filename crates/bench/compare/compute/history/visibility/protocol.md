# Which Histories Can Identify a Decision Rule?

## Scope and Prior Information

This is an analytical investigation. It makes no change to a learner. No network fit, archived training outcomes, held-out seeds, simulator rollout, or test split is involved. Reproduce the calculations with the Python standard library.

Exploratory calculations before this protocol established the history ceilings in three [existing tasks](../attribution/README.md), tested the hidden model and its linear control on short prefixes, and located an example of conflicting history orders. They also showed losses after changing the parameters. The examples and budgets below are development cases. They do not supply independent confirmation.

The new questions concern **observational equivalence**. Can an unlimited number of three-step records separate a hidden model from two alternative mechanisms? What can the fourth observation reveal? How much regret remains unavoidable after a fixed information budget? Freeze the law, information budget, comparisons, and calculations specified here before tabulating those bounds. Keep guarantees under stated assumptions separate from claims about an actual environment.

## A New Terminal Decision

At each of five steps choose an action A in {−1, +1} and observe a binary outcome R. Both actions always reveal the outcome. The contract stipulates that the law of `U = A(2R − 1)` is independent of the choice given the past. All learners receive the same signs U. Fixed actions suffice to acquire them. Choosing actions adaptively cannot reveal any additional hidden signal. No private observation or choice based on a future outcome is available.

After the fifth sign, receive an independent known price C uniform on [0, 1]. Choose either C for certain or the uncertain contract paying `(1 + U₆)/2`. There is one terminal choice. Score its expected reward, excluding the five observations used by every rule. The realized sixth sign never enters training, memory, or a later decision. This design gives no license to treat unobserved outcomes after choosing a safe action as random omissions.

The learner may issue one probability for the uncertain contract, accepting it above the quoted price. Ties have zero probability. A single model state and constant working memory per trajectory suffice for the proposed forecast. No extra validation data are available.

## Population Laws

Each episode starts independently. The primary law H has a fair hidden sign Z. It stays the same with probability (1 + ρ)/2 between successive steps. An observed sign agrees with the current hidden sign with probability (1 + r)/2. Transition and measurement noises are mutually independent over time. Let q = r², a = ρq, and b = ρ²q. Here 0 ≤ ρ < 1 and 0 ≤ r ≤ 1. Only the signs U are observed.

The two alternative laws use the same parameters and means for their first three signs. Both use a conditional sign distribution with the specified forecast as its mean.

- Pair uses the exact H conditional mean given at most the last two signs.
- Linear uses H's best affine forecast from the entire prefix at each successive time, starting at zero. The sequence starts at a known episode boundary. This construction does not require that all higher moments be invariant under time shifts.

Use the following development points. Fast and Faint check loss of identification. Fresh tests zero persistence.

| Point | Persistence | Reliability |
| --- | ---: | ---: |
| Strong | 19/20 | 4/5 |
| Middle | 9/10 | 2/3 |
| Moderate | 7/10 | 3/5 |
| Fast | 1/2 | 1/2 |
| Faint | 9/10 | 1/10 |
| Fresh | 0 | 1/2 |

## Comparisons and Work

First grant the numerical parameters to every method. Compare the true H forecast, the full affine forecast, the last two signs, the last sign, and a constant forecast of zero for U. Include the best one-bit summary of the full prefix, granting this reference unrestricted access to history until compression. For each pair of mechanisms (H, Pair) and (H, Linear), also compute the optimal decision when the unknown mechanism is chosen once with equal probabilities. All training and deployment episodes then follow that one mechanism. Conditional on it they are independent. The mixture calculation is an information bound. It allows two simultaneous likelihood evaluations.

Use the difference in expected terminal return from the optimal rule for the actual law. Show the loss for using the wrong mechanism in each direction. For both pairs compute total variation for one independent four-step record and a lower bound on expected regret with 48 and 192 such records. These match the 192 and 768 paid observations in 64 and 256 three-step records. Include all possible histories. Check law identities and expected returns with exact arithmetic at the small horizons. Bound rounding in any numerical lower bound.

Separately, give the learner only M independent three-step records from H, with M = 4, 16, 64, and 256. Count 3M paid observations. Estimate a by averaging the two adjacent products within each record and b by averaging products at distance two. First clip a to [0, 1], then b to [a², a]. At a = 0 use a zero forecast. Otherwise set ρ = b/a and q = a²/b. For an estimated q = 1 use ρ times the most recent sign even after a prefix that would be impossible with those parameters.

Give the same estimates to all forecasting rules. Use the multinomial distribution over the three possible averages of adjacent products, with floating-point summation checked against a small exact case. Compare loss on the same law and after switching from Strong to Middle, Middle to Strong, and Strong to Moderate between training and deployment. Use no feedback to select a rule. All transfers concern new parameters within H. The alternative mechanisms separately test changing the structure.

## Interpretation

Treat the hidden recurrence as an opportunity only if it gains over the best affine control with the same information. Also ask whether that gain survives using a shorter history, uncertainty in the estimates, and changes in the mechanism. An exactly optimal rule for a known binary hidden model establishes no general default. If alternative mechanisms agree on all observable training records but prefer different behavior, identify what further information is necessary before fitting a more expressive learner. A change in how many steps are observed together can matter even at the same total outcome count.
