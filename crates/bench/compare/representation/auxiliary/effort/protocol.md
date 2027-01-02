# Equal Priors and the Cost of New Transitions

The [menu study](../order/README.md) found a CartPole gain at 128 visits when shuffling every menu. That policy requested 50.96 transitions per decision versus 39.47 for the reference. This test changes the order of equal stored priors inside the public search implementation. Its stream follows node allocation, so it need not reproduce the path-based permutation in that study.

## Questions

Use three search allowances for both stable and shuffled decisions. Let Short, Capped, and Long denote 32 visits, 128 visits with at most 32 new transitions, and 128 visits respectively. The cap comes from the short visit budget and applies to both tasks. Root inference is separate. Each deployment uses its own state distribution.

* On CartPole, expect the new permutation to improve Long and reduce the fall from Short to Long. Check whether the gain over stable order survives the common cap. Test the interaction by comparing Long minus Short between orders.
* Check the same contrasts on Pendulum without assuming improvement. Changes in the number of visits on an unfinished elimination round can change action choice even when both searches buy the same number of predictions.
* Analyze separate fixed observations. At Long, measure the number of new transitions each order needs. Repeat both searches on each observation with the smaller of their two counts as a common cap. Require exactly that many recurrent rows for both orders. Compare recommendations, root visit vectors, strict Q reversals, and the number of completed visits. This counterfactual costs two extra searches and uses both outcomes to set the cap. It cannot estimate a deployable policy's return.

## Design

Use the same full public observation, learned dynamics interface, deterministic transitions, depth 16, discount 0.97, zero leaves, uniform priors, sequential halving, zero root noise, and one outstanding path per tree as the menu study. Keep physical action IDs fixed. Prior order changes only under `Config::shuffle_equal_priors`. For fixed comparisons use the same lane seed in both orders and repeats. Retain stable ordering of chance outcomes. Log the sum of measured initial and recurrent rows, actual tree visits, stop reasons, root count imbalance, and tie rates. Reconcile new transitions with nodes excluding each root. A visit can reuse a terminal or a cutoff. A node ceiling can interrupt a halving phase. Neither the visit budget nor the transition ceiling guarantees equal wall time.

Use seeds s = 41,000,000 + 10,000t + 100b, with task index t = 0 for CartPole and 1 for Pendulum, and b = 0 through 7. Use s + 1 for 32 paired episode starts per block, s + 2 for 512 uniform diagnostic observations, and s + 3 for their search seeds. There is no calibration. Stop real episodes at 500 or 200 steps respectively.

Report each mean, paired change, counts of better, equal, and worse episodes, and the standard error across eight paired block means. Keep every block, including declines, and distinguish full visits from early returns. Use exact ties within the search scores. No return threshold determines whether a result appears.
