# Python Examples for Batched Search

Install the [optional extension](../device.md#call-rust-from-python) first. Run each example independently, except where a section reuses the table below. For the Rust API see [batched tree search](../device.md).

## Search a Table

The input has one mapping per state. The example holds a terminal payoff on each outgoing edge of state zero. The second root can only select action zero.

```python
from arbolearn_native import Table

row = {
    "player": 0,
    "value": [0.0],
    "legal": [True, True],
    "priors": [1.0, 1.0],
    "child": [1, 1],
    "reward": [[0.0], [1.0]],
    "discount": [0.0, 0.0],
}
table = Table([row, dict(row, legal=[False, False])])
result = table.search(
    [0, 0],
    budget=32,
    row_budgets=[32, 8],
    exclude=[[False, False], [False, True]],
)
assert result.action == [1, 0]
assert list(map(sum, result.visits)) == [32, 0]
```

## Expand States on Demand

`arbolearn_native.Recurrent` runs the [batched host driver](../device.md#predict-a-batch-on-the-host). It needs only the installed wheel. The example below models one decision. Action 1 earns more. The model evaluates each distinct edge once even though the two roots have separate budgets.

```python
from arbolearn_native import Prediction, Recurrent, Transition

start = Prediction("live", 0, [0.0], [1.0, 1.0])
end = Prediction("done", 0, [0.0], [None, None])
seen = []

def expand(requests):
    for query in requests:
        seen.append((query.state, query.action))
        yield Transition(end, [float(query.action)], 0.0)

model = Recurrent([start], expand, key={"live": 0}.__getitem__)
answer = model.search([0, 0], budget=32, row_budgets=[8, 32])
assert answer.action == [1, 1]
assert list(map(sum, answer.visits)) == [8, 32]
assert sorted(seen) == [("live", 0), ("live", 1)]

# Enumerate once, then search without calling Python.
seen.clear()
table = model.materialize(2, batch_limit=1)
assert len(seen) == 2
seen.clear()
assert table.search([0, 0], budget=32, row_budgets=[8, 32]) == answer
assert not seen
```

## Run an Affine Model

In Python pass nested lists or arrays in the same [matrix layout](../device.md#fit-affine-dynamics). Omit the head for uniform priors and zero bootstrap. In this example waiting raises the price by one. Selling now pays the current price. With one step of lookahead, waiting at a price of 1 is worth `0.75 × 2`. At a price of 8 it is worth `0.75 × 9`.

```python
from arbolearn_native import Affine

wait = [[1, 0], [1, 0]]
sell = [[0, 1], [0, 0]]
head = [[0, 0, 1], [0, 0, 0]]
model = Affine([[1], [8]], [wait, sell], [0.75, 0], head)
answer = model.search([0, 1], budget=2, max_depth=1)
assert answer.action == [0, 1]
assert answer.qvalues == [[[1.5], [1.0]], [[6.75], [8.0]]]
```

## Compare Root Rules

For the Python table [above](#search-a-table), these two rows keep a snapshot on the model's backend. The same call works with `Latent`. Use the player who should determine the target. Split the batch if that index varies.

```python
batch = table.search([0, 0], budget=32, targets_for=0)
teacher = batch.targets(use_visits=True)
greedy = batch.targets()
assert greedy.policy == [[0.0, 1.0], [0.0, 1.0]]
assert batch.values(temperature=0.5) == batch.targets(temperature=0.5).value
```

With external arrays, supply a nonempty rectangle of scalar Q values. Counts must fit in unsigned 32-bit integers. Masks are boolean and exclude arbitrary padding. An eligible score must be finite even when it has no visits. The default is greedy with uniform ties. Choose one of `visits`, `epsilon`, `temperature`, or `elite` per call.

```python
from arbolearn_native import RootBatch, root_targets

q = [[1.0, 9.0, 3.0]]
mask = [[True, False, True]]
counts = [[3, 3, 1]]
assert root_targets(q, eligible=mask, visits=counts).value == [1.5]
batch = RootBatch(q, eligible=mask, counts=counts)
assert batch.values(epsilon=0.5) == [2.5]
assert batch.targets(use_visits=True).policy == [[0.75, 0.0, 0.25]]
```

## Reuse a Searched Tree

The only action earns one and leaves the state unchanged. Four steps followed by a prediction of ten give `1 + 1/2 + 1/4 + 1/8 + 10/16 = 2.5`. Revaluing the tree preserves the original report.

```python
from arbolearn_native import Affine

model = Affine([[1]], [[[1, 1], [0, 0]]], [0.5], [[0, 10], [0, 0]])
trees = model.search([0], budget=32, max_depth=4, search_single_action=True, retain_tree=True)
del model
report = trees.result()
scores = trees.revalue(player=0, epsilon=0.25)
assert scores.values(use_visits=True) == [2.5]
labels = trees.targets(interior={"epsilon": 0.25}, root={"use_visits": True})
assert labels.policy == [[1.0]]
assert labels.value == [[2.5]]
assert trees.result() == report
```

## Supply the Next Action

Use the same inputs for a single pass and for a batch with several trace decays. See [the column layout](../device.md#return-targets-for-a-batch).

```python
from arbolearn_native import TraceBatch, off_policy_returns

# Two steps in one lane. The next action has probability 1/4 and Q of 4.
data = ([[1], [8]], [[1], [0]], [[1], [0]], [[4]], [[0.25]])
assert off_policy_returns(*data, gamma=0.5) == [[2.0], [8.0]]
batch = TraceBatch(*data)
assert batch.run(gamma=0.5, trace_decay=1.0) == [[2.0], [8.0]]
assert batch.run(gamma=0.5, trace_decay=0.0) == [[1.5], [8.0]]
```

## Compare Tree Backup and Retrace

Here two lanes share the same root. Both have an initial reward of one and a terminal reward of four. The Q values are 2 and 6 with equal target mass. The two recorded successor actions differ.

```python
from arbolearn_native import RootBatch

roots = RootBatch([[2.0, 6.0]], counts=[[1, 1]])
steps = dict(
    rewards=[[1.0, 1.0], [4.0, 4.0]],
    discounts=[[1.0, 1.0], [0.0, 0.0]],
    next_actions=[[0, 1]],
    successors=[[0, 0], [0, 0]],
    use_visits=True,
)
backup = roots.traces(**steps)
retrace = roots.traces(**steps, behavior=[[0.25, 0.25]])
assert backup.run() == [[6.0, 4.0], [4.0, 4.0]]
assert retrace.run() == [[7.0, 3.0], [4.0, 4.0]]
assert retrace.run(trace_decay=0.0) == [[5.0, 5.0], [4.0, 4.0]]
```

At unit discount the first lane backs up `1 + 4 + c (4 − 2)`. Tree Backup uses `c = 0.5`. Retrace clips `0.5 / 0.25` to one. Setting the trace decay to zero leaves the one-step expectation. Replace the initial matrix with `table.search(..., targets_for=0)` to reanalyze from a tree. The [RLax comparison](../../performance/targets.md#from-root-scores-to-off-policy-returns) includes both algorithms.

## Compute State Targets

Use the scores at the [current decision](../device.md#compute-state-targets) to recover the V-trace targets. Compare the centered returns at two trace decays.

```python
from arbolearn_native import RootBatch, vtrace

rewards = [[1.0], [8.0]]
discounts = [[1.0], [0.0]]
behavior = [[0.5], [1.0]]
target = vtrace(
    rewards, discounts, [[3.0], [2.0]], [[2.0], [0.0]],
    target=[[0.5], [0.5]], behavior=behavior,
)
assert target == [[6.0], [5.0]]

scores = RootBatch([[2.0, 4.0], [2.0, 2.0]], counts=[[1, 1], [1, 1]])
recording = scores.vtrace(rewards, discounts, [[0], [1]], behavior, use_visits=True)
assert recording.run() == target
advantages = scores.advantages(
    rewards, discounts, [[0], [1]], behavior, use_visits=True, gamma=0.5
)
assert advantages.run(trace_decay=1.0) == [[0.5], [3.0]]
assert advantages.run(trace_decay=0.0) == [[-1.0], [3.0]]
```

## Compute Advantages

The [centered return](../device.md#compute-advantages) keeps the unit rewards at a baseline of `1e16`. A cut after the second step stops the final reward from affecting the first two.

```python
from arbolearn_native import AdvantageBatch, TraceBatch, gae

rewards = [[1.0], [1.0], [-1.0]]
discounts = [[1.0]] * 3
values = [[1e16]] * 3
cuts = [[False], [True], [False]]
args = rewards, discounts, values, values
frozen = AdvantageBatch(*args, cuts=cuts)
assert gae(*args, cuts=cuts, trace_decay=0.5) == [[1.5], [1.0], [-1.0]]
assert frozen.run(trace_decay=0.0) == rewards

# An ordinary path with the same centered rewards and cuts.
path = TraceBatch.from_edges(rewards, [[1.0], [0.0], [1.0]])
assert path.run(trace_decay=0.5) == frozen.run(trace_decay=0.5)
```

## Keep Small Rewards on Long Paths

The [compensated scan](../device.md#keep-small-rewards-on-long-paths) carries the last unit through two large opposing rewards.

```python
from arbolearn_native import TraceBatch

m = 2.0**54
batch = TraceBatch.from_edges([[-m], [m], [1.0]], [[1.0], [1.0], [0.0]])
assert batch.run()[0] == [0.0]
assert batch.run(compensated=True)[0] == [1.0]
```
