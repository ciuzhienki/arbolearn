# Exact Draws and One Batch of Scores

## Decision and Scope

Keep the existing search, greedy decision, and training targets fixed. Test two separate changes. Can an integer visit index accelerate existing draws and replay without changing any of them? Can a caller obtain a scored sample from a bounded integer posterior through the ordinary model interface in one batch? No test here determines whether using that law to play a game improves return.

[Commit](commitments.sha256) to independent validation, A, and B keys of 32 bytes. Record validation before opening the two test keys. No selection on either test panel. Use one validation block and 24 blocks in each test panel. The [schedule](scope.py) derives an index seed, a Stations map with prefix `0x76`, a random order for the two tasks, and separate draw and timing streams per task. Share the index inputs across architectures. Never pool validation with either panel.

Development used synthetic streams including 9 and 10, Stations map 1974, and earlier validation positions. In particular a narrow walk alone slowed a sharply concentrated distribution on x86-64. Retain the wide walk if the total exceeds 64 bits or two draws agree with probability above one half. The initial step uses the largest possible number of skipped slots. The added sum of squares costs one 128-bit word per sampler. This is a performance choice. Both walks map every rank to exactly the same slot.

## Visit Index and Replay

Link the [previous](../endpoints/library.sha256) and [candidate](library.sha256) libraries into one [tester](index/pair.rs) on x86-64 and AArch64. Use release builds with overflow checks, one code generation unit, and one pinned logical CPU per host. The x86-64 build enables AVX2 and FMA. Shuffle the seven cases for each block. After one untimed pair, take two rounds of a random order and its reverse. Sum four times per arm. Require exact answers on every execution and identical non-clock receipts on both architectures.

| Case | Slots or Pushes | Timed Work |
| --- | ---: | --- |
| Short | 32 | 16,384 draws |
| Menu | 256 | 16,384 draws |
| Large | 4,096 | 16,384 draws |
| Buffer | 65,536 | 16,384 draws |
| Peak | 4,096 | Same draws with one count replaced by `2^46` |
| Wide | 255 | Same draws with every count in the upper half of `u64` |
| Replay | 5,119 | 256 updates of 32 rows in a full ring of 4,096 |

Ordinary counts are random words modulo 31. Exclude building the index from the draw clock. Check all actions and final generator state. Replay includes sampling, probabilities, importance weights, a deterministic priority calculation, and writing updates. Start after insertion and eviction. Use priorities from 1 through 251. Check the row, slot and both floating fields of every sample, the final entries, and completed update count. No network is fitted.

Separately require byte agreement of 256 generated plans, winners and generator states with an [independent linear calculation](oracle/portable.py). Include one-slot support, constant multipliers, counts above one machine word, and the wide integer boundary. Check exact joint laws, support, and [group bounds](oracle/proof.md) on finite examples.

## Scored Decisions

Use the previous [fixed teacher inputs](../endpoints/measure/input.rs). Stations computes each requested score with the trained CPU network, using 64 starts sampled without replacement on each map. Go reads stored legal scores on the previous 48 validation positions and 96 positions per test panel. Its repetitions cover new random streams on those positions. They give no new task or position evidence. Inputs and dense references are prepared before timing. Only the dense paths and the untimed checks can inspect all replies.

Each pass requests four independent draws **with** replacement per root. Repeat for four passes. All methods must return the selected actions, their scores, and their multipliers. The target is proportional to the integer count times the multiplier. Use the previous rounding and bounds `6171993..=45605201`. One batch means the labels can be chosen together before receiving any score. Production models must supply invariant replies under regrouping.

| Method | Work Inside the Clock |
| --- | --- |
| Shared | Build the visit index per request, plan once, call `OneStep::values_at` and sample the replies |
| Reuse | Build one index per root and reuse it across the four passes |
| Endpoint | Use the earlier independent discovery lists with the same evaluator |
| Literal | Retain all literal proposals, deduplicate the requested scores, and replay the original acceptances |
| All | Score the whole observation with `values_at` and sample from exact cumulative masses |
| Ordinary | Use the existing `OneStep::values` to deliver the same dense result |
| Cache | Pay the complete ordered evaluation and build dense cumulative masses once per root |
| Mask | Emulate the shared request with a planner exclusion list and `values` |
| Direct | Use the shared plan and call the scorer directly |
| Full | Score every action directly on every pass |
| DirectCache | Cache the direct dense scores and masses after the first pass |
| Immediate | Score newly encountered actions as needed in sequential rejection, with a memo per request |

For the first seven methods use 1 and 32 roots per call, with a partial final call as needed. The five remaining methods use individual roots. The [worker](measure/worker.rs) discards one shuffled sweep and its reverse. Sum two further shuffled sweeps and their reverses per block. Include validation, allocation, planning, scoring, and answer generation in the clock. Check every returned score against the dense reference outside it. Require identical answers within each coupled family and the exact initial and recurrent counts. Endpoint, Literal and Immediate target the same law with different couplings. The [reader](audit.py) verifies the order and work separately.

Report times per request, paid actions, model batches, waves, centered scores and the minimum expected distinct actions and aligned groups of eight touched per independent batch. These lower bounds do not cover sequential queries or reuse across requests. The centered score subtracts the exact dense expectation and measures a sampling residual. It does not compare policies.

## Frozen Comparisons

Every contrast uses a strict bound on the candidate time divided by the reference time. Count a tie as a miss. Keep failures and decide the claims individually.

| Scope | Candidate | Reference | Bound |
| --- | --- | --- | ---: |
| Each CPU, Short, Menu, Large | New index | Previous index | 0.90 |
| Each CPU, Buffer, Peak, Wide, Replay | New index | Previous index | 1.10 |
| Each task | Shared1 | Mask1 | 1.00 |
| Each task, each batch size | Shared | All | 1.00 |
| Each task, each batch size | Shared | Literal | 1.15 |
| Each task, each batch size | Shared | Endpoint | 1.00 |
| Each task | All1 | Ordinary1 | 1.00 |

Each panel contributes 14 index and 16 application comparisons. For each, multiply the upper tail of `Binomial(24, 1/2)` by 60 and cap at one. Require adjusted `p ≤ 0.05`, which needs 20 wins. Use the fourth and twenty-first ordered ratios for simultaneous median intervals since `120 Pr(Binomial(24, 1/2) ≥ 21) < 0.05`. Report median, ratio of sums, worst ratio, and block. Independent blocks are an assumption. Machine load can correlate signs across runs. Hardware, library, and compiler choices limit generalization.

For a transparent index optimization require exact conformance, a simultaneous upper median bound below 1.10 on every CPU and case, and at least two of the three short-to-large speed claims on both panels of one CPU. Report the other CPU separately. An ordered subset operation can be useful even when another sampler is faster. Require exact conformance and replicated wins over single-root masking and over ordered dense scoring at both batch sizes on the workload recommended for that operation. Compare all cached, direct, and sequential alternatives before recommending it. Only recommend a particular sparse plan over a competing plan where its own bound passes. Nothing here authorizes a change of policy law.
