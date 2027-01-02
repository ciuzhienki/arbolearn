# Parallel Planning References

Choose an experiment by the output you need. [The product decisions](../../../../../docs/alpha/parallel.md) separate application changes from research implementations. [The operator contracts](../../../../../docs/design/details/planning-operators.md) distinguish exact arithmetic, equality in law, asymptotic claims, and empirical comparisons.

## Start with a Reference

| Requested Output | Reference and Independent Check | Where the Contract Can Fail |
| --- | --- | --- |
| Policy on a generated tree | [Recursive search](recursive/README.md), [variational law](duality/reference.md), and [level order](levels/README.md) | [Generation order](paths/README.md), [precision](rounding/README.md), and [support](conditional/README.md) |
| Continuation estimates from particles | [Twice SMC](twice/README.md), [particle rules](particles/README.md), and [particle replacement](resampling/README.md) | [Rare outcomes](chance/README.md), [equivalent states](relink/README.md), and [proposal changes](proposals/README.md) |
| Library draws in one batch | [Visit index, selected scores, and independent check](discoveries/README.md) | [Query optimality](discoveries/oracle/proof.md) applies to a specified sampling law with bounded integer multipliers. |
| One training packet | [Bounded lists](endpoints/README.md), [signed signal](centering/README.md), and [gain](projection/README.md) | A signed signal can change unpaid probabilities. Taking a policy step requires a separate guarantee. |
| Several independent scored actions | [One batch](drawset/proof.md), [reverse KL](drawset/reverse.md), and [neural scores](boards/README.md) | [Model decisions](move/README.md) and [nonnegative training labels](costfloor/README.md) |
| Reduce the error of a single payoff | [Discovery orders](conditioning/README.md) and [the convex floor](gradients/bounded/floor.md) | [Full integration on small sets](conditioning/positive.md) and [adverse packets](../../../measurements/samples.md) (`conditioning/tables/exceptions.tsv`) |
| A gradient and a bounded payoff from the same draws | [Signed correction](gradients/README.md), [convex backup](gradients/bounded/README.md), and [resident updates](gradients/device/README.md) | [A shared student](gradients/student/README.md) and [fresh delivery costs](gradients/device/delivery/README.md) |
| One binary action | [Random majority](majority/README.md) and [shifted gaps](majority/offset/README.md) | [Noisy winner scores](majority/README.md) and an unbounded batch size |
| An expectation over shared futures | [Overlapping densities](matching/proof.md), [coupled estimates](sharing/README.md), and [fixed paths](overlap/README.md) | Missing density information or a changed continuation |
| A complete fixed-policy calculation | [Parallel blocks](blocks/README.md), [exact correction](bitwise/README.md), and [trajectory generation](motion/README.md) | Serial boundary checks, device transfers, and the cost of a competing CPU plan |
| A trained policy | [Distillation](distill/README.md), [fixed labels](labels/README.md), and [an independent backend check](labels/backends.md) | Changes to the model, state representation, disturbance, or legal actions |

## Compare Execution Costs

- For [independent CUDA trees](spread/README.md), compare prepared play, repeated reads of one forest, and an entire call with uploads. Include short calls, duplicate controls, and first-use timings.
- For long [CUDA returns](propagation/README.md), measure rebuilding a plan, uploading fresh inputs, and reusing a verified plan separately. The [proof](propagation/oracle/README.md) covers changes to the replay schedule.
- For real networks, start with [host graphs](hostgraph/README.md), [session reuse](sessions/README.md), [residency](resident/README.md), [CPU affinity](affinity/README.md), and [matched predictors](transport/README.md). Report cold and repeated calls separately.
- Check root batches with [complete legal lists](scoped/README.md) and [repeated roots](runs/README.md). The [independent clock audit](runs/README.md#independent-check-of-the-clocks) distinguishes real differences in work from variation in elapsed time.
- For allocation, separate the [value of an observation](opportunity/README.md) from [forecast accuracy](forecast/README.md) and [decision sensitivity](sensitivity/README.md). The [validation panel](arena/README.md) includes flat simulation.

## Run Offline

From the repository root, the first group requires only Python 3.11 or later and the standard library. Passing these checks establishes no timing claim.

```sh
d=crates/bench/compare/compute/parallel
python3 -BS "$d/recursive/test_rmcts.py"
python3 -BS "$d/twice/test_twice.py"
python3 -BS -m unittest discover -s "$d/drawset"
python3 -BS "$d/majority/test_majority.py"
python3 -BS "$d/majority/offset/test_offset.py"
python3 -BS "$d/costfloor/test_cert.py"
python3 -BS "$d/costfloor/verify.py" --self-test
python3 -BS "$d/motion/test_motion.py"
```

Run `scripts/test/parallel` for the wider CPU checks with Rust. Once the [measurement cache](../../../measurements/README.md) contains the selected groups, replay the archived evidence below. Each command requires its inputs and fails on missing data. None launches a new collection.

```sh
scripts/test/compute scoped
scripts/test/compute runs
scripts/test/compute labels
scripts/test/compute boards
scripts/test/compute gradients
scripts/test/compute conditioning
scripts/test/compute endpoints
scripts/test/compute centering
scripts/test/compute projection
scripts/test/compute discoveries
scripts/test/compute spread
scripts/test/compute propagation
scripts/test/compute blocks
scripts/test/compute bitwise
scripts/test/compute transport
```
