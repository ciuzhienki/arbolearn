# Grouped Evaluation on Three Public Datasets

## Inputs

Use the following public releases from the UCI Machine Learning Repository under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Dataset | Authors | File | Rows | Inputs |
| --- | --- | --- | ---: | ---: |
| [Iris](https://archive.ics.uci.edu/dataset/53/iris) | R. Fisher (1936) | `bezdekIris.data` | 150 | 4 |
| [Wine](https://archive.ics.uci.edu/dataset/109/wine) | S. Aeberhard and M. Forina (1992) | `wine.data` | 178 | 13 |
| [Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) | T. Brooks, D. Pope, and M. Marcolini (1989) | `airfoil_self_noise.dat` | 1,503 | 5 |

The [fetch script](fetch.sh) verifies the SHA-256 digest of each uncompressed input before writing the three files. Keep original measurements outside the repository. All model fitting and scoring runs in Rust.

## Protocol

Fix these choices before the first run. Shuffle each dataset with seed 317, then use five [grouped folds](../../../../../src/learning/_folds.rs). For Iris and Wine keep identical feature vectors together regardless of their labels. For Airfoil keep all frequencies from an observed combination of angle, chord length, flow speed, and displacement thickness together. This tests transfer to unseen combinations. A comparison using independent rows with the same ordering measures the effect of the grouping rule. Neither split guarantees that each physical factor is unseen.

Use training folds only to [standardize](../../../../../src/learning/_standardizer.rs) each input by its population deviation. Use zero on a constant column. Add an intercept after scaling. For both supervised models set the ridge penalty on the summed objective to one, including the intercept. Keep the same fits and predictions for every reported metric.

* On Iris and Wine compare the most frequent training label, three centers with one majority label per center, and a three-class logistic fit. Only the last two stages of the first learned classifier use labels, to assign majority labels to centers and score predictions. Fit the centers on features only, using seed 318 plus the fold number starting at zero. Use the overall majority for any empty cluster. Ties go to the first class. Report held-out accuracy for all three methods. Report natural log loss and the sum of squared probability errors for the logistic fit.
* On Airfoil subtract the training mean from the response, then fit linear regression. Restore the mean to predict noise levels. Compare the mean predictor and the fitted model by root mean squared error and mean absolute error. Report both with and without grouping by experimental conditions.

Pool held-out rows with equal weight. For root mean squared error take the square root after pooling squared errors. Keep all folds, including adverse outcomes. No fold selects a model or a setting. The training sets overlap. Treat the results as descriptive measurements.
