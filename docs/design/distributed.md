# Parallel Collection and Learning

[`RunnerPool`](../../src/rl/_runner/_batch/_pool.rs) runs environment steps concurrently. One caller performs batched inference and owns training. A lane can hold an in-process simulator, a child process, or a connection to a worker on another machine. The [Burn learners](../../crates/burn/src/lib.rs) can divide a training batch between GPUs on the learner host.

Start with the [four-process example](../../crates/envs/examples/collect.rs). It trains a single Q table from 32,000 real steps and evaluates the greedy policy on 100 fresh episodes.

```sh
cargo run --release -p arbolearn-envs --example collect
```

Pass `-- --gym` for four [Gymnasium workers](environments.md#gymnasium). Both variants train on `CliffWalking-v1` with a 200-step cutoff. The expected return for the shortest safe path is −13.

## Choose a Collector

| Work per Environment Step | Collector | Cost to Account For |
|---|---|---|
| A cheap local function | `collect_batch` | Environments advance in sequence |
| A slow simulator | `RunnerPool` over native runners | One persistent thread per lane and a barrier per step |
| A process with a blocking runtime | `Remote::spawn` | A request and reply through pipes |
| A worker on another machine | `Remote::connect` | Network round trips and the slowest lane |

```rust
use arbolearn::rl::RunnerPool;
use arbolearn_envs::{CartPole, Task};

let lanes = (0..8).map(|i| CartPole::default().runner(37 + i));
let mut pool = RunnerPool::new(lanes)?;
let mut rollout = Vec::new();
pool.collect(&mut learner.policy(), 128, &mut rollout)?;
let report = learner.update(&rollout, &mut shuffle)?;
```

Here `learner` is a `CategoricalPpo` and `shuffle` is an independent `Rng`. Each round gathers all current observations, calls `BatchPolicy::act_batch` once, and sends one action to each worker. The result has one chronological vector per original lane. Each call clears the output first. A reset, action stream, and environment stream belong to their lane. The policy sees the stable lane index and an episode-start flag. Training metadata stays on the caller thread.

For PPO, freeze a policy for an entire rollout. Update only after the barrier and keep the trajectories separated until computing returns. The learner checks the identity of the frozen policy locally. A worker receives neither weights nor a policy handle. For off-policy training, compute multi-step returns separately per lane before inserting into replay.

## Start a Worker

In one terminal run a fixed environment on a loopback socket. Port zero asks the operating system to pick a port. The worker prints the bound address.

```sh
cargo run --release -p arbolearn-envs --bin worker -- CliffWalking-v1 --listen 127.0.0.1:7611
```

In another terminal start a collector. Each connection gets its own environment, so the same endpoint can serve several lanes.

```sh
cargo run --release -p arbolearn-envs --example collect -- 127.0.0.1:7611 127.0.0.1:7611
```

For another host, bind the worker to that host's loopback interface and connect through an authenticated tunnel. The wire format is plaintext and provides no authentication. Keep the listener private. The supplied [worker](../../crates/envs/src/bin/worker.rs) accepts only loopback bind addresses. It uses standard input and output when `--listen` is absent. Reserve standard output for protocol data in that mode.

For custom tasks call `serve` with two streams or `serve_tcp` on an accepted connection. The server constructs the task. An incoming request can only reset that task or take a step. Use a finite deadline with [`Remote`](../../crates/envs/src/remote.rs). For example, a local SSH client can start a remote worker directly through `Remote::spawn` with a fixed host and command. Keep host verification enabled. Each process owns its own pipes. Check `remote.spec()` for the expected task, bounds, and time limit before calling `typed`. A compatible vector length alone says nothing about the meaning of its coordinates.

## Recover a Lane

- A reset or batch inference failure takes no real actions in that round. Previous successful rounds remain in the output. A stateful policy must restore or discard its own memory after a failed call.
- A failed step can leave other lanes one transition ahead. The pool drains their replies and records successful transitions. `PoolError::Workers` lists all failures in lane order. Never resubmit the whole round.
- A task error allows a fresh reset. A timeout, unexpected sequence number, invalid frame, or disconnect closes the remote session. A timed-out action may already have taken effect. Start a new session and use `pool.replace(index, runner)`. Discard any return queue or recurrent state tied to the interrupted episode.
- `into_runners` joins the workers and returns each local runner or its panic payload. Dropping a spawned session reaps the child. A remote simulation needs its own persistence scheme to continue an unfinished episode. Learner checkpoints cover the [model and optimizer](learning.md#resume-a-neural-learner).

## Train on Several GPUs

The [CartPole example](../../crates/burn/examples/distributed.rs) starts eight Rust child processes. Pass the device count and the number of rollouts. A list of socket addresses after the rollout count replaces the local workers. Use `CartPole-v1` on those endpoints.

```sh
cargo run --manifest-path crates/burn/Cargo.toml --example distributed -- 1 40
cargo run --manifest-path crates/burn/Cargo.toml --no-default-features --features cuda --example distributed -- 2 40
```

The CUDA example checks `arbolearn_device::cuda::device_count()` before starting workers. Zero devices or a request above the visible count fails with an error. Use one device for a CPU run.

Create a learner on GPU zero and call `learner.set_replicas(&[Device::cuda(1)])`. The same method works for Double DQN, both PPO variants, and the policy and value network. Pass `&[]` to disable extra devices. Use the [CUDA build settings](learning.md#neural-networks) on a host with the requested devices.

The [optimizer](../../crates/burn/src/_parallel.rs) partitions a training batch into contiguous ranges that differ in size by at most one. Empty shards sit out. Each replica starts from the same weights, computes its mean loss, and scales its gradient by its share of the rows. Gradients move to the primary and sum in device order. Adam steps once. DQN target synchronization counts this step once. A failed shard rejects that optimizer step. Earlier steps in a multi-step training call can already have completed.

Use a model whose outputs are independent across rows. Batch-dependent statistics and stochastic layers can change the result. Extra replicas incur parameter copies, reduction, and synchronization. See the [measurements](../performance/standard.md#parallel-training) before choosing a device count. The learner uses a single host and a central optimizer. Remote workers run environments only.

## Worker Protocol

The [codec](../../crates/envs/src/remote/codec.rs) uses one newline-terminated ASCII message per request or reply. Separate fields with spaces. A line including its newline is at most 1 MiB. A vector or action mask has at most 65,536 entries. Both limits apply.

| Message | Fields in Order |
|---|---|
| Server greeting | `mcts-env/1 id max_steps observation_space action_space` |
| Request | `seq reset rng` or `seq step rng action` |
| Reset reply | `seq reset rng frame` |
| Step reply | `seq step rng end reward discount frame` |
| Task error | `seq err message` |

The sequence starts at one. A zero step limit means no declared limit. A space is `d n` for indices below `n` or `b n` followed by `n` lower and upper bound pairs. A value uses one index or exactly the declared number of coordinates. A frame contains an observation, the count of allowed slots, then the ordered slots. A terminal or continuous action space uses a zero count. `c`, `t`, and `x` denote continuing, terminated, and truncated steps. Discount lies in [0, 1].

The environment stream uses four decimal `u64` words. Rust workers return the words after the task has consumed its draws. The Python bridge seeds Gymnasium at reset and echoes the words. The client accepts an updated stream only after validating the full response. See the [malformed frame tests](../../crates/envs/tests/protocol.rs) and [process and socket tests](../../crates/envs/tests/workers.rs).
