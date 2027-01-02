# What Evidence Can a New Policy Use?

The [generators](generate.py) stop before any policy improvement. Each returns an `Evidence` record with a graph, original action labels, and a cost ledger. Treat the graph as read-only across evaluations. A new rule may change the ranking on its support. It cannot visit a missing action, correct an invalid state identity, or recover information removed during aggregation.

## Callbacks and Conventions

- `predict(s)` returns a pair of prior weights and value in the current player's units. Supply a dense row in original action order. An empty row signals a terminal state and the value gives its exact score. At live states weights must be nonnegative with positive total. An action of weight zero is outside the represented model.
- `step(s, a)` returns immediate reward r, signed discount d, and the next state. The score is `r + d V(next)`. Use the current player's units for r. In two-player zero-sum games change the sign of the discount when the mover changes. Keep a positive sign for a repeated turn. The magnitude cannot exceed one. Even a zero discount must lead to a real terminal state.
- Use finite values. The model quantities become binary64 before allocation. Tickets in [0, 1) can be integers, floats, or exact fractions. State keys used for merging must be immutable dictionary keys that determine the future transition law and evaluator at that depth.
- `e.labels[i][k]` maps local slot k of state i back to its original action number. Labels are in increasing order. Leaves use the given value with weight one and have no action slots. A live cutoff at the root therefore supplies a value alone. Never use a leaf's missing index as a Python subscript.

## Three Sources

**Finite model.** `enumerate_model(root, depth, predict=predict, outcomes=outcomes, penalty=1.0)` unrolls a finite model, sharing states within one depth. For each supported action, `outcomes(s,a)` yields all tuples of positive external weight, r, d, and next state. Normalization is within an action. Repeated states at later depths receive new rows, so cycles terminate at the depth limit. Interior predictions have weight zero. Exact continuation at the horizon requires correct leaf values.

**Complete samples.** `rollouts(root, depth, count, predict=predict, step=step, draw=draw)` shares one root observation. At each active lane and depth, `draw(lane, depth)` supplies a ticket for the current prior. A stochastic step may sample an external outcome. The sampler keeps the original lanes and priors without likelihood correction. This is evidence from fixed proposals. Off-policy or dependent draws need separate justification.

Pass that tape to `empirical(tape, merge=False, penalty=1.0)`. Each observed first action has one outcome per trajectory that took it. Later occurrences have one supported action and one outcome each, so every rule gives the same root Q for that action, the sample mean of complete discounted returns including cutoff values. The root still uses its original prior restricted to observed actions. For example, three paths with returns 0, 0, 1 on one action and one return of 1 on the other give Q = (1/3, 1). With equal prior weights the prior value is 2/3, while the pooled sample mean is 1/2.

Restricting the prior to observed actions can bias even an estimate of its own value. Take prior (0.9, 0.1), returns (0, 1) and two independent draws. The supported prior gives values 0, 0.1 and 1 with probabilities 0.81, 0.18 and 0.01. Its expectation is 0.028. The ordinary trajectory mean has expectation 0.1 and supplies an essential comparison.

With `merge=True`, every state at a given depth pools observed actions. Within each action, identical reward, discount, and successor triples receive the corresponding count as outcome weight. Action weights remain priors. Interior predictions still have weight zero. The merged graph permits new combinations of paths and can change the quantity being estimated. A stochastic model can have sampling error and selection bias even with a valid key. Matching forecasts cannot certify state identity.

**Allocated tree.** `allocated(root, credits, c, predict=predict, step=step, offset=offset, max_depth=None)` keeps separate occurrences. Use a deterministic step. At each expanded occurrence with n credits place D = n − 1 systematic points on the prior from `offset(path)`, where path is a tuple of original action numbers. Count exact points using the represented weights and half-open intervals. The graph includes only actions with positive counts. Set the prediction weight to 1/n and the penalty to `c/√D`. With zero edge rewards and the appropriate player signs, reverse KL gives the [recursive posterior](../recursive/README.md) on that support. A tree with weights (1023, 1, 0), 16 draws, and offset 1/2 visits only the first action. Full enumeration also misses the third.

## Same Samples, Different Claims

Run `python3 -BS crates/bench/compare/compute/parallel/factor/test_generate.py`. The [tests](test_generate.py) check both ticket boundaries and an independent fold against the recursive scores. This example runs from the generator directory.

```python
import generate as g

def predict(s):
    return ((1, 1), 0) if s < 2 else ((), 0)

def step(s, a):
    return s * a, 1, s + 1

tape = g.rollouts(0, 2, 2, predict=predict, step=step, draw=lambda lane, t: lane / 2)
paths = g.empirical(tape)
pooled = g.empirical(tape, merge=True)
```

The two paths take actions (0, 0) and (1, 1). Their separate root scores are (0, 1). At the shared state both second actions are now available. Maximizing gives (1, 1), and averaging with the prior gives (1/2, 1/2). Suppose instead that the state key omits a dependency on the first move. Let action 1 at this state pay −1 after a first action of 0. Both recorded trajectories and forecasts can stay identical. The true optimal first-action scores are now (0, 1). Such a history must remain part of the state.

## Costs

The `queries` field counts all calls to `predict`. It includes live predictions and terminal lookups. Expansions count calls to the action model. Transitions count individual returned outcomes. Log offsets for the tree and action draws for the trajectories. Unused slots count parked credits or trajectory steps after early termination. Replaying one tape retains its generation ledger in each view. Charge model work once when using both views.

`text_bytes` counts the actual ASCII bytes of `text(graph)`. A hypothetical packed stream using eight bytes per scalar has four header words, L + 1 level endpoints, four words per state, two per action, and four per outcome. The label map adds one word per action. The separate tape uses one lane count, one end per lane, three words per observation (state symbol, value, and prior length), every prior weight, and three words per step (action, reward, and discount). These sizes exclude key dictionaries, Python object overhead, scratch space, and evaluator outputs.

Both example views charge four transitions, three live predictions, and two terminal lookups. The tape uses 288 logical bytes. The path and pooled streams use 416 and 352 bytes respectively, plus 32 bytes each for labels. The same pooled graph obtained by enumerating the model would need four transitions, two live predictions, and one terminal lookup. Graph equality alone does not establish equal work.
