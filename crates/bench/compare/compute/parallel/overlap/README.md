# Check a Decision after Delayed Correction

[The protocol](protocol.md) fixes the two input streams, the design, the 41 rules, the score, and the conditions for considering a more expensive run. This is a synthetic estimator study with a shared simulator. It makes no GPU, runtime, or transfer recommendation.

## Offline Verification

Use Rust 1.91 or later and Python 3.11 or later with their standard libraries. Run from this directory. The compiler must check integer overflow even in optimized builds.

```sh
sha256sum -c source.sha256
rustc --edition 2021 -D warnings -C codegen-units=1 -C overflow-checks=yes -O main.rs -o overlap
rustc --edition 2021 -D warnings -C codegen-units=1 -C overflow-checks=yes -O --test main.rs -o tests
./tests --test-threads 1
python3 -BS -m unittest discover -p 'test_*.py'
python3 -BS geometry.py
python3 -BS mirror.py
python3 -BS boxes.py
```

These commands use hand packets only. The Python oracle builds cumulative masses from individual probabilities, lists all compatible source permutations, and applies rational weights. It also checks all five price signs independently of the rounding used to store a result. Rust evaluates the 24 control steps. Python sums distance hinges and uses the intervals that produce a gate hit. A second calculation checks the grid truth against continuous integrals. Both languages share the declared grid and rule order. The exact Mirror calculation uses no input key.

## Reproduce a Committed Study

The independent collector chooses the phase and supplies an existing file containing its 32 raw research key bytes, along with the corresponding SHA-256 commitment. Keep the raw key separate from the Rust workers. A study input contains artificial ranks and impulses. The two phases use different domains and independent keys. Each phase uses exactly one expansion for the full grid. Use a new work directory for every run and keep it outside the source tree. The main study requires its own freeze after development.

With the shell variables `phase`, `key`, `commitment`, and `work` set to these inputs, run the following commands. The phase is `dev` or `main`. Each scores directory must be new. Use one, two, or four local workers. Use one when replaying on a single core.

```sh
set -eu
set -C
python3 -BS inputs.py "$phase" "$key" "$commitment" > "$work/words.bin"
words_digest=$(sha256sum "$work/words.bin" | cut -d ' ' -f1)
binary_digest=$(sha256sum ./overlap | cut -d ' ' -f1)
printf '%s\n' "$binary_digest" > "$work/binary.sha256"
python3 -BS collect.py "$phase" "$work/words.bin" "$words_digest" ./overlap "$work/run" --jobs 1
receipt_digest=$(sha256sum "$work/run/run.json" | cut -d ' ' -f1)
printf '%s\n' "$receipt_digest" > "$work/receipt.sha256"
```

Record the source lock and executable fingerprints independently before collection. Verify them against the sealed materials. Check the receipt against the retrieved raw archive after collection. Only use the following development command with `phase=dev`.

```sh
python3 -BS review.py dev "$key" "$commitment" "$binary_digest" "$receipt_digest" "$work/run" > "$work/result.json"
```

Only a surviving passive candidate can warrant a main study. Use the separate main commitment and its own work directory. Supply the retained development archive and independent digests, with the variables prefixed by `dev_`. Both streams are verified from scratch.

```sh
python3 -BS review.py main "$key" "$commitment" "$binary_digest" "$receipt_digest" "$work/run" \
    --development "$dev_key" "$dev_commitment" "$dev_binary_digest" "$dev_receipt_digest" "$dev_work/run" \
    > "$work/result.json"
```

A remote collection needs only the compilation sources, Python sources, committed words, and the transport digest. Build the executable on the worker. Run only the collection step there. Retrieve the scores, ordered timing logs, executable fingerprint, and collection record. The offline verification stage regenerates the input from its key and checks all observations. Keep the original source files, phase, commitment, key for authorized reproduction, and machine and compiler information with the research material. Store raw scores and reports outside Git.

## Read the Results

- `ledger` reports the logical work of one decision. `collection.timing` records shared timing by design and shard. The end-to-end collection wall time is in `run.json`. A sum over workers is CPU work only if measured with CPU clocks. Here worker elapsed times can overlap.
- `ticks_checked` must equal the score stream length divided by four. A missing observation, a changed score, an unexpected log, an incorrect commitment, or an impossible posterior stops verification. Treat incomplete output as invalid.
- `analytic` records exact margins, gate differences, and threshold flags. `slices` shows pooled and conditional outcomes. `centers` compares an empirical mean squared error with the known variance curve of a center. The supplied forecast is synthetic.
- `comparisons.passive` and `comparisons.active` report each declared pair. Development only rules out a high-cost follow-up when the weighted disagreement ceiling is small. Main confidence limits apply to repeated sampling on this grid. The descriptive `candidate_pairs` and `vs_direct` arrays also retain negative differences. A pass against one comparator alone is insufficient.
- `budget_decisions` reports a unique decision per candidate and access setting. The [combined decision](decision.py) requires all declared comparisons. The main run must also pass independent verification of the development record. The [deterministic ceilings](boxes.md) in `active_expected_bounds` preclude promotion under active access. The `mirror` entry separately bounds the probability of certifying such a gain even with perfect decisions. A small difference from a strong generator can matter scientifically despite inadequate statistical power for a more expensive study.

## Limits

The scorer knows the hidden context to integrate consequences. The estimates have no such access. The cost table records a hypothetical common forecast head as input, without measuring a neural network. The extra work for true models, diagnostics, or calibration could change which method is attractive. Cheap, direct common noise, ordinary strata, and the residual generators are active challenges to the use of posterior matching.
