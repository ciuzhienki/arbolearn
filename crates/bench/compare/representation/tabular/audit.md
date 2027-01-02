# Independent Check of the Supervised Fits

The [NumPy and SciPy check](audit.py) reproduced all **96** supervised and baseline scores in [the results](../../../measurements/index.md#representation-tabular) within the tolerances below. For the remaining **12** cluster accuracies it checks integer counts and pooling only. The [Rust example](main.rs) exports the shuffled row order, fold assignments, and metrics. It keeps the fitted weights, scaling parameters, and cluster centers private. The check therefore compares scores and uses the exported order as input.

## Check the Splits

The script verifies the [input digests](fetch.sh) and requires every original row exactly once per partition. It reconstructs the [grouping rule](protocol.md) from feature values. Assign larger groups first to the least populated fold, breaking ties by first occurrence and fold number. Both Airfoil partitions must use the same row order.

| Dataset and Split | Training Rows by Fold | Distinct Keys | Keys Spanning Folds | Test Rows With a Key in Training |
| --- | --- | ---: | ---: | ---: |
| Iris, grouped | 120, 120, 120, 120, 120 | 149 | 0 | 0 / 150 |
| Wine, grouped | 142, 142, 142, 143, 143 | 178 | 0 | 0 / 178 |
| Airfoil, grouped | 1,204, 1,203, 1,204, 1,204, 1,197 | 106 | 0 | 0 / 1,503 |
| Airfoil, by row | 1,202, 1,202, 1,202, 1,203, 1,203 | 106 | 106 | 1,503 / 1,503 |

The Airfoil key omits frequency. Every test row in the row split shares its four experimental conditions with a training row. The grouped split separates combinations, while individual factors can recur.

## Refit and Score

For each of the 20 folds, estimate the input means and population deviations on the training rows. Map constant columns to zero. Append a column of ones and penalize its coefficient alongside the other weights.

* For classification, solve `Xᵀ(softmax(XW) − Y) + W = 0` with SciPy's hybrid root solver. The labels form the one-hot matrix `Y`. The unit ridge makes this the unique minimum of summed cross entropy plus half the squared weight norm. Use the first class at a tie. Score natural log loss and the sum of squared probability errors over all three classes.
* For regression, subtract the training response mean. Append an identity matrix to the design and matching zeros to the response. Solve by singular value decomposition and restore the mean. This minimizes summed squared error plus the squared weight norm.

The reference fits passed a 1e−8 limit on the Euclidean norm of the logistic gradient or the linear normal equation residual. The largest was 8.95e−12. Pool individual held-out errors with equal row weights and take the square root after averaging squared errors for RMSE. Separately, the rounded fold scores must reproduce each pooled score within 2e−12.

| Score | Largest Absolute Difference | Limit |
| --- | ---: | ---: |
| Majority and logistic accuracy | 4.44e−13 | 2e−12 |
| Log loss | 1.89e−8 | 1e−6 |
| Brier loss | 1.70e−8 | 1e−6 |
| Mean and linear regression errors | 4.92e−13 | 1e−10 |

## Reproduce the Check

Run `scripts/bench/tabular --audit --fetch` from the project root, or replace `--fetch` with the directory holding the verified inputs. To refit without a new Rust run, point `work` at the directory printed by the [Rust run](README.md#run) with `--fetch`. This check used Python 3.12.12, NumPy 2.5.5, and SciPy 1.18.1.

```sh
d=crates/bench/compare/representation/tabular
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B "$d/audit.py" "$work/uci" "$work/folds.csv" "$work/results.csv" --details
```

The optional `--details` prints each fold's training statistics and runs a separate sensitivity check. Using all rows to estimate input scales leaks test features into the fit. On every fold that change exceeded the score tolerance. The smallest absolute change was 4.08e−4 in classification log loss and 8.18e−7 in linear RMSE. These extra fits have no role in the reported predictions.
