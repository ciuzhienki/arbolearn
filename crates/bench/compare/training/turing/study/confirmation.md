# Confirm the fixed-replay T4 comparison

Freeze after [validation](validation.md). JAX with scan unroll eight and integer powers had the smallest geometric mean time among four complete controls. Compare this to the Lt worker, then compare Lt directly to the stock Rust graph worker. Keep the original shapes, fixed replay, method, evaluator and toolchains. The hypothesis concerns the **whole fit** on this hardware and workload. The graph example is a specialized trainer.

Run [confirm.py](../confirm.py) on each of the two unused, previously committed keys in order. Use a fresh single T4 allocation per key with four host CPUs, 16 GiB requested host memory and a 3,500 s ceiling including two builds. Run the 12 generated seeds in order. For each seed alternate which comparator is tested first. Within each comparison measure Lake, Cliff and Inventory. In each task use two isolated pairs of new processes, Lt first then peer first. The first Rust worker supplies the common replay. Measure training before inference. Each process does three initial calls, at least 800 ms of its own additional work and 41 timed calls per operation. Do not use a shared warmup or cut observations based on clocks.

## Numerical and statistical decisions

Require stable replay, strict full loss and legal Q comparisons, online and target snapshots, and the worker's repeated-output checks. Include every reported greedy disagreement, mean and initial policy return. A numerical failure rejects the strict claim. Keep incomplete reports, finish the remaining seeds and use any follow-up only for diagnosis. An operational failure allows rerunning the same plan after a documented repair. No implementation selection using these keys.

For each training block use the median and the 39th ranked time (nearest rank p95). For each seed take the geometric mean of Lt/peer over the six task and order pairs. Use the 2nd and 11th ranks among the 12 seed ratios as a two-sided interval for the median. Under independent sampling each miss probability is at most 26/4096. For three preregistered endpoints on both panels, the family bound is 0.0381. Loads can be serially correlated. Conclusions are conditional on the two sessions. Blocks, calls and tasks are repeated observations within seeds.

Require upper limits under 0.95 for warm median versus tuned JAX, 1.15 for p95 versus tuned JAX and 0.80 for warm median versus stock. Report task medians and both orders. Inspect any task median above 1.10, or an order difference over ten points before recommending a configuration. Report setup, first fit, peak memory where available, warm predictions, planning costs excluded by the protocol, observed clocks, compilation, worker time and total cost separately. No default change follows this test.

### Reproduction

The input inventory SHA-256 is `4280b4795736c254e541bfebe0394c8134d94a17b4ded896894ab411db297813`. Use the [same environment](development.md) and fresh output and target paths. Generate a new key for independent sampling. Keep it outside Git.

```sh
python3 -BS -c 'import secrets,sys; sys.stdout.buffer.write(secrets.token_bytes(32))' >"$key"
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -B \
  crates/bench/compare/training/turing/confirm.py "$out" "$target" --key "$key"
```

### Replacement registration

The original second allocation was preempted after eleven completed comparisons. It restarted on the same input. A host restart disconnected the collector during the first comparison of that attempt. The provider terminated the job. Only progress logs survive. The local random seed file became inaccessible after the restart and there is no returned panel to score. Keep B incomplete. The first panel and all thresholds stand.

Run a full third allocation C in place of B, without changing the input inventory, code, comparators, launch schedule, decision rules or budget per allocation. Its independently generated 32-byte seed has SHA-256 `a7e533ea3099185a9ba23b06330578d8a559f666478773f6a79494d3cef01304`. No partial comparisons enter the estimate. Retain costs from all attempts.
