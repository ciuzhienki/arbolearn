# Sparse Labels for a Shared Model

### Questions fixed before fitting

1. On fresh contexts with an accurate student, can the [pair correction](pairs.md) reduce label error by at least half relative to the existing integrated signed teacher (Budget)?
2. Can it cut forward divergence after 512 updates by 5% against Budget?
3. Does that training gain survive the strongest fixed alternative selected on other worlds, including biased gradients, supervised fits and dense updates within the same query allowance?

Use identical teacher menus and identical four-list plans across all sparse methods. Estimate a separate effect for each task. The earlier [game study](../gradients/student/README.md) and [label bounds](../centering/oracle/proof.md) informed this design. A count-only smoke run used seed 101 to check output shape. No smoke seed enters the comparison.

### Panels

Each panel key is 32 random bytes. Its SHA-256 commitment precedes development. Derive each independent 64-bit seed from the first eight bytes, big endian, of SHA-256 on the key followed by the ASCII string `kind/task/index`, starting at index zero. Use separate fit and risk streams. Report keys with results. This local commitment prevents accidental seed changes and does not certify a date.

| Panel | Worlds per task | Key commitment |
| --- | ---: | --- |
| dev | 8 | `d0e1b3c870e848533c3cbca15d1ede3629412210a9cedcd84aab1a1c75902fba` |
| validation | 12 | `2b9d5df54222c1907eea84b1fd182bf04174d08f9070a6ee40ab75cdf27c75d7` |
| a | 48 | `ebcfb9f6b090458e99b9c6ff2b02595d0f74b100e6691f4b7457db7385b02bc7` |
| b | 48 | `2e4859e9c2328eed7d0ce86db8ea224fcbdb7182e90923a1feb1c03f5321bc66` |

The experimental unit is a world, with its own contexts, parameters where relevant, and plan seeds. Never count individual actions, checkpoints or contexts as independent worlds. The seven [generators](tasks.rs) include the following tasks.

| Task | Menu | What varies |
| --- | ---: | --- |
| flat | 256 | Uniform prior and a tiny linear effect in the earlier multiplier box |
| choice | 128 | Nonuniform feature-based prior and a larger linear effect |
| small | 16 | Short lists, nonlinear residuals and action noise |
| skew | 128 | Heavy head, small multiplier floor, interaction and action noise |
| shift | 128 | Reversed preferences in the first half of training, nonlinear residuals and noise |
| storage | 41 | A synthetic battery decision with losses, a ramp limit, three future price scenarios and a terminal value |
| airfoil | 32 | Measured noise, sampling alternatives at different distances from a preferred frequency |

The first two linear teachers include integer rounding. Storage scores use a one-step maximization for each future scenario. The other cases challenge the linear model. Airfoil uses the [verified UCI input](../../../representation/tabular/README.md) with SHA-256 `74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3`. Partition the 106 physical settings, keyed by all inputs except frequency, once into four disjoint panels. Within each panel draw eight settings for testing per world and train on the rest. All repetitions are conditional on this dataset and partition. The action sets, prior and utility are constructed. This does not measure aircraft design quality or performance on other physical datasets.

### Controls and training

Every model starts at the prior. The common eight-feature student multiplies it by the exponential of a linear score. All gradients use pre-update probabilities. Each fit visits 512 independent training menus once and evaluates on the same separate 64 menus at steps 1, 4, 16, 64, 256 and 512. Keep the final iterate. Project coefficients to a ball of radius eight for every method and count projections. Count parameter-gradient clipping separately.

- Winner uses four exact samples. Budget calls the existing [training example](../../../../../../examples/posterior/sampler/gradient.rs). Fill imputes the arithmetic mean of paid multipliers.
- Feedback uses the [bounded reciprocal correction](proof.md). Once uses just the initial ordering. Impute drops the last-list correction. Inverse uses the unclipped [inclusion correction](learning.md). Limited also clips the parameter gradient at norm one.
- Pairs uses all ordered pairs. Pair uses the first two lists and ignores the remaining prepaid ones. Static always uses the prior as the proxy.
- Subset matches normalized distributions on paid labels. Hajek divides both sides by exact inclusion probabilities before normalizing. Inclusion corrects just the target and uses the full student.
- Logfit regresses log multipliers on action features with a separate weighted intercept per menu. Weight by prior times multiplier divided by inclusion probability. Temperature uses the same procedure on log prior alone. Fit accumulated centered normal equations with a positive ridge. Report the costs of solving at all six checkpoints.
- Quota and quota-fit buy a full menu when accumulated sparse credit suffices. Carry unused credit forward, update on the current menu and spend no future credit. Full and full-fit buy every label every time, as extra-information references. The two dense gradient methods use exact target probabilities. Dense regressions use inclusion one. Prior makes no updates.

Fit constant gradient steps `1/32, 1/8, 1/2, 1, 2, 4` or ridge penalties `1e-8, 1e-5, 1e-3, 0.1, 1, 10` for each task and method. Minimize the mean across worlds of `log(KL + 1e-12)`, weighting steps 64 and 512 equally. Retain the two best settings per method on development. On validation select one of those two, then the strongest charged comparator by the same objective among all except Pairs, Pair, Static, Full and Full-fit. Include Prior. Break ties by smaller setting then name. One extra development pass per method is available for a documented mechanism failure before validation. If used, freeze its rationale and limits before rerunning. No tuning on a or b. Set a cap of four aggregate CPU hours for the initial training and risk panels. A timeout or implementation failure invalidates the affected panel. Preserve the attempt and identify the cause before repeating.

### Mechanism and endpoints

For risk, generate 128 fresh contexts per world at each fixed diagnostic student proportional to `p x^α` for `α = −1, 0, 0.5, 0.9, 1, 1.25`. Only diagnostics have access to the full vector to construct this student. The primary student is 0.9. Compare mean squared Euclidean label error. Track KL, parameter error, worst context, negative mass and frequency. Check noise at agreement. Counterexamples include reversed preferences, very biased priors, saturation and using the same list twice.

The three primary paired differences are

- Half the Budget label error less Pairs error at 0.9.
- Budget KL less Pairs KL at step 512, minus the larger of 5% of Budget KL and 1e−8.
- The same training contrast with the strongest validation-selected charged alternative.

Use medians and the 13th and 36th ordered paired differences of 48 per panel. The binomial tail union bound over seven tasks, two panels and three endpoints controls familywise noncoverage below 5% without independence between comparisons. Require a positive lower endpoint in both panels for a supported improvement on one task. Report adverse cases, including a rise exceeding 10% and 1e−8 in the training contrasts. Describe action agreement, mode regret measured in units of the scaled teacher multiplier, expected multiplier gap, total variation, and movement from the prior. No action-quality claim follows from KL alone.

A supported mechanism or conditional training gain warrants further study. A recommendation needs a win against the strongest charged control, independent cost measurements and tolerable downside. Universal defaults require independent downstream tasks and are out of scope. Compare paid labels, actual unique readings on Airfoil, training work and full information. Evaluate warm timing on a reserved core after freezing methods. Treat concurrent panel timings as accounting only. Generation precomputes all teachers and held-out references for the harness. Synthetic per-query costs or break-even points must not be presented as observed end-to-end savings.
