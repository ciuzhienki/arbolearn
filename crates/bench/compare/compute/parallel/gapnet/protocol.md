# Can One Prediction Improve the Action Gaps?

## Scope and Information

Run one development screen on [Stations](../waves/world.md). All methods know the deterministic rules and public fares. At an initial state with previous station p and current station h, destination a gives immediate reward r and successor (1, h, a). All 32 starts with the same h share the continuation vector. Transfer of this idea requires an observable key that determines a finite ordered list of successors independent of the incoming history. The model may share continuation work across those starts. It must still score all immediate rewards for each distinct start.

[Earlier results](../forecast/README.md) motivate checking whether errors common to all actions distract a small model. Keep the [single existing scalar network](../neural/training.md), with digest `58f985dab57f0dfba0292f2262b820323d9d66a93d3dcf3369d869497067ef27`, as a fixed reference. Do not use any earlier evaluation maps or open the earlier confirmation panels.

## Two Matched Models

Let V(t,h,a) be the exact value of the state with previous station h and current station a at turn t. Let L be its best immediate gain. Both use ticks. Compute V for training only, solving 128 maps with seeds from `0x4e4e0000` through `0x4e4e007f` as in the scalar fit. While solving, store L from the same 33,554,432 edges. For each map and each of eight turns t, form 32 examples indexed by h. Include turn zero as additional training data and turn seven where V equals L. In deployment the first action uses only t = 1.

Use the 32 offsets relative to h in the scalar model's torus order. The 88 inputs are the 32 values L/8, the next 32 centered fares, and the 24 presence, mean, and busy features from the [scalar model](../neural/model.rs). Construct the last 56 by reusing the row for (t,h,h). This incurs 32 further gain calculations per training example. Neither network receives exact continuation values as inputs.

Draw two distinct offsets i and j per example uniformly without replacement. Use SplitMix64 with increment before mixing and low-tail rejection. The address is `0xb477000000000000 | (seed << 16) | (t << 8) | h`. Draw i in 0 through 31, draw in 0 through 30, and skip i for j. Each model receives 65,536 scalar labels, the same count as the old model with a different layout. The shared training solve computes 1,048,576 exact values, 16 times the number entering the loss. The final turn supplies 8,192 labels with identically zero residual, leaving 57,344 at earlier turns. The input uses all 1,048,576 local maxima.

Use one hidden layer with 96 ReLU units, 32 linear outputs, and 11,648 parameters. Let e be prediction minus (V − L)/32 at each labeled offset.

- M minimizes (eᵢ² + eⱼ²)/4.
- G minimizes (eᵢ − eⱼ)²/4. Its expected loss is 16/31 times the variance of errors over the 32 offsets, using divisor 32. A common shift cancels. Only relative scores can be interpreted.

Use the same initialization and shuffle streams, scale, Adam settings, batch size 128, and learning rate schedule in updates as in the scalar fit. Initialize hidden weights in input order and output weights in action order, varying the hidden index fastest. Use binary32 fused operations for hidden and output sums. Only the two sampled outputs need gradients. Train for 16 passes over the 32,768 examples, 4,096 updates in all. Freeze each final model without validation or checkpoint selection. The scalar fit used eight passes over twice as many examples. Matching labels and updates does not equalize arithmetic, information per example, or the supervision given to individual outputs.

## Controls and Cost

For every method break action ties by the smallest absolute destination index. Score the chosen first action followed by exact optimal play. One tick equals 1/32 of a return unit.

- Z maximizes r. AL maximizes r + L. AN uses r plus 32 times the scalar network output. M and G use r + L plus 32 times the respective output. Combine the terms in binary64. All four continuation methods form the vector just once for each requested h. They compute all local moves on demand. Per such h charge 1,024 local gain calculations, including the immediately reused (1,h,h) row for M and G. AN evaluates 32 network rows. M and G each evaluate one row of 32 outputs. Z has no continuation.
- R relaxes only the revisit penalty from turn two onward. Then each continuation depends only on its current station. Solve turns two through seven using 6,144 moves in total. At turn one restore the actual penalty and compute all 32 continuations with 1,024 moves per requested h. Pick the first action by adding the actual initial rewards. R uses the complete schedule and needs no fitted model.
- Full solves all 8,192 live states with 262,144 moves using the compact rules. Lazy solves only turns two through seven in full, then only the needed states at turn one and the requested starts at turn zero. For each later turn and current station, sort the 32 continuation scores including all rewards except the nonnegative revisit penalty. This upper bound is independent of the previous station. Check that station's penalties in sorted order until the next bound cannot improve the result. Charge 224 sorted rows and 7,168 bound evaluations plus each inspected penalty and the initial moves. Compare both exact solvers against an independent dynamic program.
- No evaluation method receives a populated transition or forecast table. Include board and input construction, grouping, inference, and argmax in the clocks. Use a single CPU, resident models, and no cache across calls. Charge model loading and training separately. Run one call per method for the first start and one for all 32 starts, in independently shuffled order per map. Count the duplicated first start in timing work only. Report medians over maps and identify the memory payloads. These are descriptive CPU measurements. L, M, and G require the same rule access, but the latter two also need public schedule statistics.

## Sample and Stop Rule

Commit a 32-byte salt and source hashes before any fits. Draw 24 fresh development maps with high byte `0x73`, 32 distinct turn-zero starts per map, and timing permutations using separate SHA-256 addresses and rejection. Check disjoint map identifiers. The [forecast panels](../forecast/protocol.md) use prefix `0x71`. The hardware study has a separate prefix. The map is the independent unit. No independent confirmation is authorized by this protocol.

For G against each of AL, AN, M, and R compute mean gain across the 32 starts on each map. Compute the average of the two largest positive losses per map, using zeros for absent losses. Report map means and one standard error for each endpoint. Also report regret, optimal decisions including ties, losses of at least four ticks, the worst change, and gap and ordering diagnostics. Record the first worst root in each pairing. The development standard deviation for AN versus AL in the earlier study was 0.271 ticks across maps, corresponding to a standard error of 0.055 at 24 maps. The smaller margins may be hard to resolve. These are development checks. They have no confirmatory error guarantee.

Require all of the following to justify any future study of G.

1. Mean gain is at least 0.0625 ticks against AL and AN and 0.03125 against M and R. These margins correspond to two and one ticks per map. Each mean minus one standard error exceeds zero.
2. Each mean tail plus one standard error is at most two ticks. Reject any loss over six ticks or more than three maps with a loss of at least four ticks in any comparison. Six is the worst paired loss in the previous one-step comparison, and three maps are one eighth of the screen. A constant positive tail fails. A zero tail meets the empirical gate but leaves risk unresolved. At zero events the one-sided 95% upper bound for any loss on a sampled map is 1 − 0.05^(1/24), about 11.7%. G has a positive mean change in the fraction of optimal choices per map against AL. Passing cannot demonstrate safety.
3. The 32-start median time for G is lower than those for AN, Full, and Lazy. Also require the median map-level ratio of G time to each such method to be at most 0.95 to discount small fluctuations. Report paired ratios against AL, M, and R. A result here does not establish a time advantage over all alternatives.

Otherwise stop. A favorable M alone cannot advance G. A smaller arithmetic count alone cannot advance either model. Any result applies to these rules, initial states, training draws, public information, and one fit per objective.
