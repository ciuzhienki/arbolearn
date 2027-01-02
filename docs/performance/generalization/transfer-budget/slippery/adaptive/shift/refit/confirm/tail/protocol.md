# Test Local Evidence of Falls

At 99% intended motion and 96 calls the [previous rule](../protocol.md) sometimes chose a move with one clean search visit, despite at least seven falls in eight calibration draws. The 13 such losses represent five history and offset pairs. Treat them as diagnostic cases only.

## Freeze One Change

Keep the [source histories, calibration, menus, and scoring](../../protocol.md). The revised rule chooses Whole for at most 18 disagreements with 96 calls, or zero with 768. Otherwise it uses Adaptive. At each state the new rule, Guard, uses Adaptive if **any** primitive at that state fell on at least four of the eight calibration draws. Else it keeps the revised choice. Decide before search, using only calibration counts and the cap. The same 1,184 setup calls serve every rule. Charge probes and partial simulations within each online cap.

Use fresh histories 800 through 895 and 1000 through 1095. Run 12 paired offsets for every history, all seven laws, both caps and all three menus, including empty and identical fits. Compare Guard with the revised rule and always using Adaptive. Reuse matched searches and identical libraries.

## Evaluate the Tail

The primary check counts policies with expected return below −1,000 at reset under 99% intended motion and 96 calls. A loss this large requires repeated falls over the 64 steps. Require fewer such policies than the revised rule in **both** panels. Count distinct history and offset pairs too. Report the worst return and worst paired loss for each starting distribution. A zero count covers this sample only.

For both the uniform distribution over 37 starts and the reset at state 36, report return, completion, and probability of any fall. Count wins and losses at tolerance 1e-8. Average over offsets and any pooled conditions within history, then compute paired standard errors over histories. Keep all cells equally weighted. Report the overall results, each panel, each menu, and each law and cap. As a separate check, retain the previous criterion for mean return against Adaptive across the grid. Require positive effects in both panels and a positive lower bound for the pooled normal 95% interval.
