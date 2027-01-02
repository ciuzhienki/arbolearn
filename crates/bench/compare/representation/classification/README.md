# Logistic Fits for Several Classes on One CPU

[Newton-CG](../../../../../src/learning/linear/_classification.rs) passed an independent gradient check on all 83 fits. The earlier nonlinear conjugate gradient solver (PR+) returned `NoConvergence` on four soft targets. Of the 79 cases both solved, Newton-CG had a lower median time ratio on 75 and ran slower in every pair on two wide inputs.

## What Converged

Each [case](../../../measurements/index.md#representation-classification) starts a fresh `Linear::<N, K>::fit_softmax` from zero with hard one-hot targets or soft distributions. The objective F is summed cross entropy plus λ‖W‖²/2. The checker recomputes stable logits, loss and the full gradient G = λW + Xᵀ(P − T) from the returned weights. It uses Python `math.fsum` for dot products and gradient accumulation. The certificate η = ‖G‖² / (2λ(1 + F)) must be at most 10⁻¹². Ridge curvature makes this an upper bound on the objective gap divided by 1 + F.

| Case | Input | Rows × N | K | Penalty | Newton Bound |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7 | Seed 197 | 48 × 6 | 5 | 0.001 | 1.82e−16 |
| 25 | Seed 251 | 45 × 5 | 6 | 0.001 | 1.87e−15 |
| 62 | Seed 433 | 44 × 5 | 6 | 0.0003 | 5.62e−13 |
| 68 | Modular grid | 32 × 6 | 5 | 0.001 | 2.40e−18 |

PR+ refreshed a shared QR factor and restarted every N(K−1) steps with a 512-step limit. Newton-CG updated that factor at each Newton step, used Hessian products without forming the full Hessian and checked the gradient again after backtracking. The measured build allowed 64 outer iterations and 512 inner steps. Across successful fits the largest η was 9.96e−13 for PR+ and 7.97e−13 for Newton-CG. The largest |ΔF|/(1 + F(Newton)) on the 79 shared successes was 4.38e−13. Each executable produced byte-identical statuses and weights on a second run outside the timer.

Cases 0 to 67 include Gaussian features at different scales, correlated inputs, hard and soft labels, and eight cases drawn from three simulated [MountainCar](../../../../envs/src/classic.rs) trajectories with heuristic imitation targets. Some cases reuse features with a different penalty or target. The three random failures were identified during solver development. Case 68 uses a deterministic grid chosen to reproduce a failure. Cases 69 to 82 add stress tests including missing classes, duplicate columns, sparse rows, and fits with more columns than rows. The panel measures optimization on selected inputs. It gives no estimate of population failure rates or task returns.

## Paired Fit Times

Each pair ran both executables on the same shuffled case order. Five pairs started with PR+ and five with Newton-CG. The generator used Python `Random(748)` to shuffle the ten orders and then each case list. Each executable did one warmup fit per case and measured four fresh fits together with Rust `Instant`. The interval includes allocations inside the API and excludes parsing and printing. The [paired table](../../../measurements/index.md#representation-classification) stores the raw nanoseconds for the four fits by case, solver and zero-based pair.

For each pair, sum times over the indicated cases and divide by four. The time columns give the median of these sums, in milliseconds. The paired ratio is the median of the ten Newton-CG / PR+ ratios of sums. The case ratio gives equal weight to each case by taking the median of its ten ratios and then the median across cases. All rows exclude PR+ failures. The MountainCar cases are part of the original group.

| Shared Successes | PR+ | Newton | Paired Ratio | Case Ratio | Faster Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 79 | 253.60 | 44.75 | 0.177 | 0.250 | 75 |
| Original 65 | 219.99 | 37.49 | 0.171 | 0.201 | 64 |
| MountainCar 8 | 3.89 | 1.98 | 0.509 | 0.833 | 7 |
| Stress 14 | 33.74 | 7.26 | 0.215 | 0.529 | 11 |

The ten aggregate ratios ranged from 0.172 to 0.184. Newton-CG won all ten pairs on 69 cases. These four cases had median ratios above one.

| Case | Input | Rows × N | K | Median Ratio | Slower Pairs |
| ---: | --- | ---: | ---: | ---: | ---: |
| 34 | MountainCar, hard target, λ = 1 | 55 × 3 | 3 | 1.095 | 5/10 |
| 72 | Tied teacher scores | 30 × 7 | 5 | 1.033 | 9/10 |
| 75 | Gaussian features, hard target | 90 × 18 | 4 | 1.089 | 10/10 |
| 82 | Wide matrix, soft target | 4 × 19 | 4 | 1.546 | 10/10 |

Case 34 split evenly. Cases 75 and 82 were consistently slower. Rebuilding a wide QR factor can cost more than the saved passes over the examples. This run did not isolate factorization time. The ranges describe repeated measurements on one x86-64 Linux host pinned to CPU 12 at nice level 13. Small fits are sensitive to timing noise.

## Check or Rerun

Run from the repository root. [The checker](verify.py) verifies the archived loss and gradient norm certificates, regenerates all inputs and recalculates all four difficult fits from [saved weights](../../../measurements/index.md#representation-classification) in feature-major order. The first two commands need only Python. The second hashes the expanded stream of all 1,660 measurements with execution order and outcome counts. Both input and timing streams have SHA-256 checks against the original bytes. Exact input replay used `CPython` 3.15.3 on x86-64 Linux and can depend on the platform math library.

```sh
d=crates/bench/compare/representation/classification
python3 -BS "$d/verify.py"
python3 -BS "$d/verify.py" --expand | sha256sum
```

The [generator](panel.py) and [Rust driver](probe.rs) can refit all 83 cases against the checkout. The following commands select the four failures and compile only two distinct shapes. Remove `--four` from both generator calls for all 28 shapes. The optional last command measures one batch of four fresh fits per case for the current checkout.

```sh
d=crates/bench/compare/representation/classification
work=$(mktemp -d)
cp "$d/probe.rs" "$work/"
python3 -BS "$d/panel.py" --four --dispatch > "$work/dispatch.rs"
python3 -BS "$d/panel.py" --four > "$work/inputs"
rustc --edition 2024 --crate-type rlib -O -C codegen-units=1 \
  --cfg 'feature="learning"' --crate-name arbolearn src/lib.rs -o "$work/libarbolearn.rlib"
rustc --edition 2024 -O -C codegen-units=1 --extern "arbolearn=$work/libarbolearn.rlib" \
  "$work/probe.rs" -o "$work/probe"
"$work/probe" < "$work/inputs" > "$work/weights"
python3 -BS "$d/verify.py" "$work/weights"
"$work/probe" 4 < "$work/inputs"
```

The historical comparison used `rustc` 1.100.1 with the flags above. The measured `src/learning/linear/_classification.rs` files had SHA-256 digests `27373b82d4de4b0c3a437e1e59557ed815a51a2670d50c1c7a676ae8d7ae4852` for PR+ and `08135a32007b505ca713070cb2114c5280c2e27ee41f50a5d085f3c8203de6ae` for Newton-CG. The archive omits the previous implementation and weights for the other 79 cases. The old solver's outcomes and paired speed comparison can only be audited from the tables. A fresh run checks the gradient and loss against the measurements for each new fit.
