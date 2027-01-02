# When to Pay for Earlier Feedback

In this finite game a player first beats the best fixed feedback schedule at eight time slots. The key at eight is seeing the current pair of routes before deciding **whether to buy any feedback**. A second answer first helps at 16 slots when the player can choose both routes and purchases freely from the available options. These are exact comparisons for a specified model over budgets 1 through 32. A small error in the model can reverse the gain.

## What the Player Sees

Use the [two maps with a shared replacement](../horizon/README.md#two-maps-and-a-shared-replacement). With equal probability either routes 0 and 7 or routes 3 and 6 used to pay. With probability one half replace one of the two, chosen uniformly, with route 4. Keep this draw fixed throughout play. Both the player and the fixed controls know this prior and the observation law. They never see the draw.

Draw an independent uniform pair of distinct routes for each of B time slots, independently of the rewards. At each available slot the player sees only the current pair, must choose one route from it, and earns one point if that route pays. Ordinary outcomes and the running score stay hidden until the end. A route can recur only when offered again.

Before seeing the outcome, the player can spend **the entire next slot** to learn this route's outcome before the next play. The skipped slot earns nothing and its pair stays hidden. This can happen at most twice and requires a slot to spare. Unpaid outcomes remain hidden. Every play scores, including one with paid feedback.

All feasible strategies have B slots. With m purchases they use `3 (B − m)` primitive route steps and spend the time of `3 m` steps waiting. For comparison, the earlier example allowed a single probe of any route. Here the menu restricts every action, and the answer itself consumes extra time. Common knowledge of the sensor and prior is given. There are no training, calibration, or model calls. The cost of solving the finite model offline is separate from this time budget.

## Optimal Choices and Controls

Let S be the set of possible worlds still consistent with all paid answers, retaining the prior proportions. Let p be the probability that route j pays given S. Write T for the expected total future points before a menu, with b slots and k answers left. For each route compare

```text
Wait(j) = p + T(b − 1, k, S)
Buy(j)  = p + p T(b − 2, k − 1, S_hit) + (1 − p) T(b − 2, k − 1, S_miss).
```

Each child keeps the worlds giving that answer on j. Omit impossible branches. Buy requires b at least two and a remaining answer. Take the maximum over both available routes and all legal choices for that menu, then average over the 28 menus. T is zero at b zero. Hidden outcomes and independent menus give no information about the world. This recursion considers every legal first choice, and induction on b establishes optimality. Break ties by avoiding a purchase, then by greater immediate reward probability and lower route number.

- **Static** picks the best complete schedule in advance, including no purchases. For each schedule it optimizes every route after seeing the actual menu and past paid answers. The checks enumerate all 5,023 schedules across the 32 budgets for a move probability of one half. Other probabilities use the following argument. For any given number of purchases, making them on the first plays is optimal. Moving a paid play ahead of an ordinary one preserves their independent menu laws. The player can ignore the early answer on the ordinary play and match its previous expected reward. If needed, an optimal paid action can ignore the previous ordinary menu, which carried no information.
- **Count** commits to exactly zero, one, or two purchases, whichever is best. It can schedule them adaptively, with mandatory purchases when only enough time remains to meet its commitment.
- **Before** chooses whether to buy before seeing each menu, then chooses an optimal route from it. It can react to earlier answers.
- **One** allows at most one purchase. **Greedy** always chooses a route of maximum immediate reward probability. It optimizes ties and feedback timing. Both can see the current menu before deciding to buy.
- **Joint** optimizes both choices under the two-purchase cap. **Free** gives every chosen outcome immediately, without consuming a slot or applying the cap. This upper bound has extra information. Knowing the true world would give at most `13 B / 28` expected points because 13 menus contain a paying route.

## Exact Comparisons

Entries are expected **total points per batch**, rounded to six decimals. The last row counts expected purchases.

| Rule | 8 Slots | 16 Slots | 32 Slots |
|---|---:|---:|---:|
| No answers | 2.928571 | 5.857143 | 11.714286 |
| Static | 2.928571 | 6.214286 | 13.159120 |
| Count | 2.928571 | 6.331349 | 13.465041 |
| Before | 2.928571 | 6.256241 | 13.253827 |
| One | 2.934311 | 6.331358 | 13.188492 |
| Greedy | 2.934311 | 6.334022 | 13.516409 |
| Joint | 2.934311 | 6.334022 | 13.517671 |
| Free | 3.515619 | 7.227391 | 14.655914 |
| Joint purchases | 0.642857 | 1.186449 | 1.624980 |

Static first selects one and two purchases at 10 and 22 slots. Count switches at 9 and 22. Before first improves on Static at 12. Joint strictly beats Static, Count, and Before for every budget from 8 through 32. It strictly beats One from 16 and Greedy from 20 within that range. For example, consider an opening offer of routes 0 and 4. Through 19 slots Joint takes route 4 with immediate probability 1/2. From 20 through 32 it chooses route 0 with probability 3/8 of a delivery and buys the answer.

The 20-slot threshold compares rules that can both decide whether to buy after seeing the menu. **Committing to a purchase changes the route choice.** At 10 slots Static buys on the opening play, leaving eight ordinary offers. On the same menu the [one-answer values](../horizon/README.md#two-maps-and-a-shared-replacement) give `(42 + 8 × 48) / 112` for route 0 and `(56 + 8 × 45) / 112` for route 4. Static prefers route 0 despite the smaller immediate reward. Four of the 28 menus have this tradeoff. Compared with taking route 4 on those menus under the same schedule, the gain averages 5/392 points per batch.

At 32 slots, optimizing route choice beyond Greedy adds only 0.001262 points. Allowing Count to time two purchases adds 0.305921 over Static at the same number of answers. Letting Joint choose the number too adds another 0.052630.

## A Fragile Improvement

At eight slots, buy only on the 18 opening menus that include a possible old winner and exclude route 4. Choose such a winner. The [one-answer calculation](../horizon/README.md#two-maps-and-a-shared-replacement) gives a later gain of 7/112 per offer against an ordinary value of 41/112. Buying leaves six more offers, so the net gain on those menus is `(6 × 7 − 41) / 112`. No second purchase helps. Averaging gives 9/1568 extra points.

Keep both plans fixed at their original prior and use the stated deterministic tie rule. Replaying Joint and Static in each world gives an average advantage of 216/784 when rewards persist and a loss of 207/784 when one moves. At actual move probability q their difference is `(216 − 423 q) / 784`, negative above **24/47**. This comparison holds the uniform choice of map and displaced reward fixed.

## If the Move Probability Is Unknown

Now choose a plan without knowing q, which may be anywhere in [0, 1]. The same q applies to either map. Keep the uniform map and replacement laws. There is no calibration history. Permit one private random choice of a complete plan before the world and first menu are drawn. The environment fixes q without seeing that choice. Static may also randomize in this way. Each selected Static plan fixes its schedule in advance and still optimizes routes using the menus and paid answers.

We solve three different problems. Let S(q) and J(q) be the optimal expected points of Static and Joint when each knows q. For a plan that does not know q, write P(q) for its expected points.

- **Floor** maximizes the minimum of P(q) for each of Static and Joint. The difference between these two guarantees compares players with equal information.
- **Margin** maximizes the minimum of `P(q) − S(q)` for Joint. A positive value means one plan beats even the Static player told q throughout the range. This Static player optimizes the schedule and routes separately for each q. The earlier [sensitivity check](#a-fragile-improvement) held both players' plans fixed at the one-half prior.
- **Regret** minimizes the maximum of `J(q) − P(q)` for Joint. The benchmark now knows q and has the same freedom to choose feedback timing. This loss cannot be negative.

Each objective can require a different plan. The columns below report the separate optima in expected points per batch. An individual batch can score less than the floor. We extended the calculation past 32 to locate the first positive margin. This exploratory calculation stops at 38 and makes no claim about larger budgets.

| Slots | Static Floor | Joint Floor | Floor Gain | Margin | Regret |
|---:|---:|---:|---:|---:|---:|
| 8 | 2.884354 | 2.932447 | 0.048094 | −0.279974 | 0.294005 |
| 16 | 6.214286 | 6.333774 | 0.119488 | −0.290978 | 0.388380 |
| 32 | 13.067602 | 13.402935 | 0.335333 | −0.060400 | 0.486451 |
| 37 | 15.265352 | 15.661889 | 0.396537 | −0.005697 | 0.532886 |
| 38 | 15.704902 | 16.114163 | 0.409261 | 0.005754 | 0.541094 |

The first floor gain comes at seven slots. Both floors are `5 B / 14` through six slots. At seven, Static guarantees 5/2 points. Joint improves that guarantee by 1/42, and a deterministic Joint plan already improves it by 1/392. This addresses uncertainty about q. The earlier eight-slot threshold concerns a known q of one half.

### Why Two Endpoints Suffice

For any fixed plan with endpoint scores x and y, `P(q) = (1 − q) x + q y`. A player who knows q can take the maximum of these lines, so S and J are convex. The minimum of P, P minus S, or P minus J therefore occurs at an endpoint. For the last case, negate the optimized guarantee to obtain regret. Crucially, for a comparison against Static the two benchmarks are **S(0) and S(1)**, each optimized independently.

Subtract the corresponding benchmark at each endpoint. Let (u, v) be the two resulting scores. Randomizing over plans gives their convex hull. For any weight w in [0, 1] the best weighted sum `(1 − w) u + w v` is an upper bound on the best minimum. We obtain that sum by carrying both scores through the menu recursion, weighting worlds by the two endpoint probabilities. The benchmark is independent of the plan. When scores tie, choose the plan with higher u or higher v to recover both extremes.

Start with the plans that maximize each endpoint. If one endpoint maximizer guarantees its score at the other endpoint too, it suffices. Otherwise intersect their lines as functions of w. At the intersection, optimize that weighted sum. If every maximizing plan favors the same endpoint, replace the bound on that side and repeat. Each strict improvement adds a new line from a finite set. Otherwise mix two maximizing plans in the proportion that equalizes u and v. Both coordinates then equal the upper bound, proving optimality. The weight w is calculated from the game. The player receives no estimate of the true q.

### A Check at the First Positive Margin

For every budget from 1 through 37, assigning weight 26/47 to the move endpoint already gives a strictly negative upper bound on the margin. At 38 this weight is optimal. Static scores 3245/196 at q zero and 1553/98 at q one. Mixing the two extreme Joint plans with approximately 0.773791 probability on the plan favoring persistence gives a guaranteed advantage of 0.005754 points. The check uses exact fractions.

**A deterministic player already wins at 38.** Use the plan that favors moves in weighted ties if the opening menu contains route 0. Otherwise favor persistence. These decisions use only the visible offer. The endpoint margins are 0.004583 and 0.006699. At every budget in the table at least one deterministic Joint plan exceeds the Static floor at both endpoints.

Reaching the **exact** Joint floor at those budgets requires extra randomness. With deterministic choices, even a plan that remembers every past menu has endpoint scores in multiples of `1 / (4 × 28^B)`. There are two equally likely worlds at one endpoint, four at the other, and at most B independent menus. We can draw the skipped menus too. Scaling the five Joint floors by `4 × 28^B` leaves denominators 129, 81, 3, 3, and 3. The same argument gives denominator 47 for the optimal margin at 38. The deterministic examples establish strict improvements without attaining these optima.

## Check the Arithmetic

Run the [known prior](test_feedback.py) and [unknown prior](test_minimax.py) checks with Python 3.11 or later.

```sh
python3 -BS crates/bench/compare/compute/transfer/feedback/test_feedback.py
python3 -BS crates/bench/compare/compute/transfer/feedback/test_minimax.py
```

One solver uses integer weights and bit sets. A second uses normalized fractions, repeated copies of equally likely outcomes, and sorted route values to check Joint and every fixed schedule for the one-half prior. It also checks the other control scores in the first table. A replay in each true world checks Joint scores and purchase counts at that prior.

For the unknown prior, the normalized solver checks the weighted sums at 38 slots for weights 0, 26/47, and 1. A separate calculation tracks six individual world scores and enumerates each offered pair. It reconstructs both extreme plans at the chosen weights for all five budgets in the second table, checks both endpoints separately, and verifies the deterministic example at 38 for every opening menu.

No records, training, or random trials are required. This example assumes a known family of six worlds, deterministic rewards within a batch, independent uniform menus, and a fixed delay price. The thresholds do not establish a general search rule.
