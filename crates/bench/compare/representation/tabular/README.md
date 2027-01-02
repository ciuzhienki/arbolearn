# Supervised Fits on Public Measurements

One run of the [fixed protocol](protocol.md) produces 108 [metric rows](../../../measurements/index.md#representation-tabular), including five held-out folds and a pooled score for each model and metric. The UCI credits, CC BY 4.0 license, grouping keys, and training choices are in the protocol. These are measurements from one partition per dataset. No setting was chosen from these results.

An [independent numerical check](audit.md) reproduced 96 supervised and baseline scores. It also checked counts and totals for the 12 cluster scores. All 106 Airfoil conditions cross folds in the row split. None cross folds in the grouped split.

## Classification

| Task | Rows | Majority Accuracy | Cluster Accuracy | Logistic Accuracy | Log Loss | Brier Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Iris | 150 | 25.33% | 73.33% | 96.00% | 0.17650 | 0.08668 |
| Wine | 178 | 33.15% | 95.51% | 98.31% | 0.07071 | 0.03413 |

Both losses use the logistic probabilities. Each row contributes one label. Predicting the largest logit maximizes the probability of a correct choice under the fitted distribution. The [demand example](../../../../../examples/classification.rs) shows how this decision changes when the task assigns different costs to errors.

The three centers fit only the features. Assigning a class to each center still needs training labels. The held-out rows never update the centers or the label counts. The split keeps duplicate inputs together and does not balance labels. This matters for the majority baseline, since a frequent training class may be rare in its held-out fold.

## Regression

| Airfoil Split | Mean RMSE | Linear RMSE | Mean Absolute Error of Mean | Mean Absolute Error of Linear Fit |
| --- | ---: | ---: | ---: | ---: |
| By conditions | 6.90161 | 4.84705 | 5.63907 | 3.77073 |
| By row | 6.90916 | 4.83624 | 5.64261 | 3.75178 |

The linear predictor reduced both errors on held-out experimental conditions. The small gap between the two splits describes this fit only. A more flexible model can depend much more on seeing other frequencies from the same conditions.

## Run

The [runner](../../../../../scripts/bench/tabular) verifies the versioned protocol and checks all three input digests. Use `--fetch` once to download the public datasets to a new directory with [Bash, curl, and unzip](fetch.sh). Alternatively supply an existing input directory. The [example](main.rs) uses Rust with only the `learning` feature. Cargo runs offline and needs the locked dependencies in its cache. The optional [independent refit](audit.md) uses NumPy and SciPy.

```sh
scripts/bench/tabular --fetch
```

The runner prints a work directory and keeps the two new CSV files there. A run with `--fetch` also stores the three inputs under `uci` in that directory. Pass it to a repeat with `scripts/bench/tabular --audit PATH_TO_UCI`. The results check uses the digest in the [catalog](../../../../../data/catalog.json). The original file is external. The links in the working protocol changed during relocation. Its [mapping](../../../measurements/pre-move.sha256) preserves the original fingerprint.

The fold file gives the zero-based index among nonempty rows of each original file. Its record order is the shuffled fit order. The exact comparison above is useful on the same build. The last digits of floating-point metrics can vary on other systems.
