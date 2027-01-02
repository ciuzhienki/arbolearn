# Preserve the two quantiles

The first small fit exposed a coupling problem. Of 54 method and temperature runs, 52 had final parameter error below 1e−8 versus the independent calculation. At β=1 Plain4 differed by 0.000174316 and at β=2 Mean4 by 0.00484909. Rust matched on both CPUs including all 2,592 decisions. Independently evaluating the same saved weights also matched within 3.34e−15 on the floating metrics. The first Python setup attempt had passed a sparse dictionary to a dense-index interpreter. Correcting the representation produced the discrepancies above.

## Diagnosis

The first divergence for Mean4 came at root 22. Before compression the two inputs differed by at most 2.17e−19. Rust's positive light level needed rounding up with probability 384/512. Using exact arithmetic for the complete statistic and rounding each entry once gave a representable positive level. One program consumed seven random words before drawing the negative support, the other two. The resulting negative entries differed by 0.000642. At root 30 for Plain4 the same mechanism reversed. The first level was representable on the Rust path and had upward probability 7/8 on the reference path. The difference after compression exceeded 0.000653. The earlier worker always matched its reference for identical binary64 inputs. The issue concerns the stability of paired streams across slightly different inputs.

### One revision before fitting

Reserve one independent 64-bit head for each sign before either lottery, even if just one sign needs compression. With common support reserve one head. Given head A and total integer weight W, draw B uniformly below W from the tail. Use rank

```text
floor((A W + B)/2⁶⁴).
```

The numerator is uniform on the integers in `[0, 2⁶⁴ W)`. The rank is exactly uniform and its continuous offset before the floor lies in the fixed relative interval `[A/2⁶⁴,(A+1)/2⁶⁴)`. This makes changes in the number of tail words irrelevant to the other sign's **leading** quantile. Boundary coincidences, changes to the heavy set and the last bits of rounded weights can still differ. Multiple-word multiply-add uses a u128 per limb, since `(2⁶⁴−1)²+2(2⁶⁴−1)=2¹²⁸−1`. Conditional on present decisions, unused independent words still have their original law.

Repeat the [numerical protocol](precision-plan.md) with identical input vectors and an extra minimal failure check. Require parameter agreement to 1e−8 on the **entire** smoke run, all decisions identical, evaluation metrics within 1e−10, identical Rust outputs for the two CPUs and unchanged error targets on both independent representations. Preserve and explain failures. A likelihood or timing result cannot relax this check.
